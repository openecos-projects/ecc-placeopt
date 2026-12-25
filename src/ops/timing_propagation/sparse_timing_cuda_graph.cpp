#include "sparse_timing_cuda_graph.h"

#include <atomic>
#include <iostream>
#include <mutex>
#include <unordered_map>

#if ECC_PLACEOPT_HAS_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

namespace ecc_placeopt::ops {

#if ECC_PLACEOPT_HAS_CUDA

namespace {

uint64_t next_graph_impl_id() {
  static std::atomic<uint64_t> counter{1};
  return counter.fetch_add(1, std::memory_order_relaxed);
}

std::mutex& graph_registry_mutex() {
  static std::mutex m;
  return m;
}

template <typename T>
std::unordered_map<uint64_t, std::weak_ptr<T>>& graph_registry() {
  static std::unordered_map<uint64_t, std::weak_ptr<T>> reg;
  return reg;
}

}  // namespace

struct SparseTimingCudaGraph::Impl {
  uint64_t id = next_graph_impl_id();
  SparseGraphKey key;
  bool captured_grad = false;
  bool has_bwd_graph = false;
  bool ready = false;
  bool failed = false;
  uint64_t replay_seq = 0;

  SparseGraphCoreFn core_fn;
  std::array<torch::Tensor, 6> static_inputs;
  std::array<torch::Tensor, 6> static_outputs_diff;
  std::array<torch::Tensor, 5> static_snapshots;
  std::array<torch::Tensor, 6> static_grad_outputs;
  std::array<torch::Tensor, 6> static_grad_inputs;
  std::array<bool, 6> output_requires_grad{};
  std::array<bool, 6> input_has_grad{};
  std::vector<size_t> active_output_indices;

  at::cuda::CUDAGraph fwd_graph;
  at::cuda::CUDAGraph bwd_graph;

  ~Impl() {
    std::lock_guard<std::mutex> lock(graph_registry_mutex());
    graph_registry<Impl>().erase(id);
  }
};

namespace {

std::array<torch::Tensor, 6> diff_output_array(const SparseGraphEvalResult& res) {
  return {res.wns, res.tns, res.worst, res.slew0, res.slew1, res.endpoint_slack};
}

struct SparseTimingGraphFn : public torch::autograd::Function<SparseTimingGraphFn> {
  static torch::autograd::variable_list forward(
      torch::autograd::AutogradContext* ctx,
      const torch::Tensor& d0, const torch::Tensor& d1,
      const torch::Tensor& i0, const torch::Tensor& i1,
      const torch::Tensor& c0, const torch::Tensor& c1,
      int64_t impl_id) {
    std::shared_ptr<SparseTimingCudaGraph::Impl> impl;
    {
      std::lock_guard<std::mutex> lock(graph_registry_mutex());
      auto it = graph_registry<SparseTimingCudaGraph::Impl>().find(static_cast<uint64_t>(impl_id));
      if (it != graph_registry<SparseTimingCudaGraph::Impl>().end()) impl = it->second.lock();
    }
    TORCH_CHECK(impl && impl->ready, "SparseTimingGraphFn invoked without active CUDA Graph state");

    {
      torch::NoGradGuard no_grad;
      const std::array<torch::Tensor, 6> raw{d0, d1, i0, i1, c0, c1};
      for (size_t k = 0; k < 6; ++k) {
        impl->static_inputs[k].copy_(raw[k]);
      }
    }

    impl->fwd_graph.replay();
    const uint64_t seq = ++impl->replay_seq;

    // Keep Impl alive as long as the AutogradContext survives, even if
    // SparseTimingCudaGraph resets or destroys its own impl_ before backward().
    static uint8_t kKeepAliveAnchor = 0;
    auto* keepalive_owner = new std::shared_ptr<SparseTimingCudaGraph::Impl>(impl);
    c10::Storage keepalive_storage(
        c10::Storage::use_byte_size_t(), 0,
        c10::DataPtr(&kKeepAliveAnchor, keepalive_owner,
                     [](void* p) { delete static_cast<std::shared_ptr<SparseTimingCudaGraph::Impl>*>(p); },
                     c10::Device(c10::DeviceType::CPU)),
        /*allocator=*/nullptr, /*resizable=*/false);
    auto keepalive_tensor = at::empty({0}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    keepalive_tensor.set_(keepalive_storage, 0, {0}, {1});

    ctx->save_for_backward({d0, d1, i0, i1, c0, c1, keepalive_tensor});
    ctx->saved_data["impl_id"] = impl_id;
    ctx->saved_data["seq"] = static_cast<int64_t>(seq);
    ctx->set_materialize_grads(false);

    torch::autograd::variable_list out;
    out.reserve(6);
    for (size_t k = 0; k < 6; ++k) {
      out.push_back(impl->static_outputs_diff[k].clone());
      if (!impl->output_requires_grad[k]) {
        ctx->mark_non_differentiable({out.back()});
      }
    }
    return out;
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    const auto impl_id = static_cast<uint64_t>(ctx->saved_data["impl_id"].toInt());
    const auto seq = static_cast<uint64_t>(ctx->saved_data["seq"].toInt());
    std::shared_ptr<SparseTimingCudaGraph::Impl> impl;
    {
      std::lock_guard<std::mutex> lock(graph_registry_mutex());
      auto it = graph_registry<SparseTimingCudaGraph::Impl>().find(impl_id);
      if (it != graph_registry<SparseTimingCudaGraph::Impl>().end()) impl = it->second.lock();
    }
    if (impl && impl->ready && impl->captured_grad && impl->has_bwd_graph && impl->replay_seq == seq) {
      {
        torch::NoGradGuard no_grad;
        for (size_t k : impl->active_output_indices) {
          if (k < grad_outputs.size() && grad_outputs[k].defined()) {
            impl->static_grad_outputs[k].copy_(grad_outputs[k]);
          } else {
            impl->static_grad_outputs[k].zero_();
          }
        }
      }
      impl->bwd_graph.replay();
      torch::autograd::variable_list result(7);
      for (size_t k = 0; k < 6; ++k) {
        if (ctx->needs_input_grad(k) && impl->input_has_grad[k]) {
          result[k] = impl->static_grad_inputs[k].clone();
        }
      }
      return result;
    }

    // Safe eager fallback if multiple forwards happened before backward or state changed.
    TORCH_CHECK(impl && impl->core_fn, "SparseTimingGraphFn backward fallback requires core_fn");
    auto saved = ctx->get_saved_variables();
    std::array<torch::Tensor, 6> eager_in;
    std::vector<torch::Tensor> req_in;
    std::vector<size_t> req_idx;
    for (size_t k = 0; k < 6; ++k) {
      eager_in[k] = saved[k].detach().clone().requires_grad_(ctx->needs_input_grad(k));
      if (ctx->needs_input_grad(k)) {
        req_in.push_back(eager_in[k]);
        req_idx.push_back(k);
      }
    }
    torch::autograd::variable_list result(7);
    if (req_in.empty()) return result;
    SparseGraphEvalResult res;
    {
      torch::AutoGradMode grad_mode(true);
      res = impl->core_fn(eager_in);
    }
    auto outs = diff_output_array(res);
    std::vector<torch::Tensor> active_outs, active_grads;
    for (size_t k = 0; k < 6; ++k) {
      if (k < grad_outputs.size() && grad_outputs[k].defined() && outs[k].requires_grad()) {
        active_outs.push_back(outs[k]);
        active_grads.push_back(grad_outputs[k]);
      }
    }
    if (active_outs.empty()) return result;
    auto grads = torch::autograd::grad(active_outs, req_in, active_grads, false, false, true);
    for (size_t idx = 0; idx < req_idx.size(); ++idx) {
      if (grads[idx].defined()) result[req_idx[idx]] = grads[idx];
    }
    return result;
  }
};

}  // namespace

SparseTimingCudaGraph::~SparseTimingCudaGraph() = default;

std::optional<SparseGraphEvalResult> SparseTimingCudaGraph::run(
    const SparseGraphKey& key,
    const std::array<torch::Tensor, 6>& inputs,
    bool grad_enabled,
    const SparseGraphCoreFn& core_fn) {
  if (impl_ && (impl_->key != key || (grad_enabled && !impl_->captured_grad))) {
    impl_.reset();
  }
  if (impl_ && impl_->failed) return std::nullopt;

  if (!impl_ || !impl_->ready) {
    auto impl = std::make_shared<Impl>();
    impl->key = key;
    impl->captured_grad = grad_enabled;
    impl->core_fn = core_fn;

    try {
      const c10::cuda::CUDAGuard device_guard(key.device_index);
      const auto opts = torch::TensorOptions().device(torch::Device(torch::kCUDA, key.device_index)).dtype(key.dtype);

      for (size_t k = 0; k < 6; ++k) {
        impl->static_inputs[k] = inputs[k].detach().clone().contiguous().requires_grad_(grad_enabled);
      }

      auto caller_stream = c10::cuda::getCurrentCUDAStream(key.device_index);
      auto capture_stream = c10::cuda::getStreamFromPool(/*isHighPriority=*/false, key.device_index);
      at::cuda::CUDAEvent sync_event;
      sync_event.record(caller_stream);
      sync_event.block(capture_stream);

      {
        const c10::cuda::CUDAStreamGuard stream_guard(capture_stream);
        const auto pool = at::cuda::graph_pool_handle();

        // Warmup runs on capture_stream before capture to stabilize CUDACachingAllocator
        // and thread-local scatter_groups caches.
        for (int warmup = 0; warmup < 2; ++warmup) {
          torch::AutoGradMode ag(grad_enabled);
          auto wres = core_fn(impl->static_inputs);
          if (grad_enabled) {
            auto wouts = diff_output_array(wres);
            std::vector<torch::Tensor> req_outs, dummy_grads;
            for (size_t k = 0; k < 6; ++k) {
              if (wouts[k].requires_grad()) {
                req_outs.push_back(wouts[k]);
                dummy_grads.push_back(torch::ones_like(wouts[k]));
              }
            }
            if (!req_outs.empty()) {
              (void)torch::autograd::grad(
                  req_outs,
                  std::vector<torch::Tensor>(impl->static_inputs.begin(), impl->static_inputs.end()),
                  dummy_grads, false, false, true);
            }
          }
        }
        capture_stream.synchronize();

        // Capture forward graph.
        SparseGraphEvalResult captured_res;
        impl->fwd_graph.capture_begin(pool, cudaStreamCaptureModeThreadLocal);
        {
          torch::AutoGradMode ag(grad_enabled);
          captured_res = core_fn(impl->static_inputs);
        }
        impl->fwd_graph.capture_end();

        auto captured_diff = diff_output_array(captured_res);
        for (size_t k = 0; k < 6; ++k) {
          impl->static_outputs_diff[k] = captured_diff[k].detach();
          impl->output_requires_grad[k] = grad_enabled && captured_diff[k].requires_grad();
          if (impl->output_requires_grad[k]) impl->active_output_indices.push_back(k);
        }
        impl->static_snapshots = {
            captured_res.arr0.detach(), captured_res.arr1.detach(),
            captured_res.req0.detach(), captured_res.req1.detach(),
            captured_res.proj_slack.detach()};

        if (grad_enabled && !impl->active_output_indices.empty()) {
          std::vector<torch::Tensor> bwd_outs, bwd_grads_in;
          for (size_t k : impl->active_output_indices) {
            impl->static_grad_outputs[k] = torch::ones_like(captured_diff[k]);
            bwd_outs.push_back(captured_diff[k]);
            bwd_grads_in.push_back(impl->static_grad_outputs[k]);
          }
          impl->bwd_graph.capture_begin(pool, cudaStreamCaptureModeThreadLocal);
          auto grads = torch::autograd::grad(
              bwd_outs,
              std::vector<torch::Tensor>(impl->static_inputs.begin(), impl->static_inputs.end()),
              bwd_grads_in, false, false, true);
          for (size_t k = 0; k < 6; ++k) {
            impl->input_has_grad[k] = grads[k].defined();
            impl->static_grad_inputs[k] =
                grads[k].defined() ? grads[k] : torch::zeros({key.num_pins}, opts);
          }
          impl->bwd_graph.capture_end();
          impl->has_bwd_graph = true;
        } else {
          impl->has_bwd_graph = false;
        }
        capture_stream.synchronize();
      }

      {
        std::lock_guard<std::mutex> lock(graph_registry_mutex());
        graph_registry<Impl>().emplace(impl->id, impl);
      }
      impl->ready = true;
      impl_ = std::move(impl);
    } catch (const std::exception& e) {
      std::clog << "WARNING: disabling SparseTiming CUDA Graph after capture failure: " << e.what() << '\n';
      impl->failed = true;
      impl_ = std::move(impl);
      return std::nullopt;
    }
  }

  // Execute via graph replay (with autograd attachment when grad_enabled).
  if (grad_enabled) {
    auto out = SparseTimingGraphFn::apply(
        inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5],
        static_cast<int64_t>(impl_->id));
    return SparseGraphEvalResult{
        out[0], out[1], out[2], out[3], out[4], out[5],
        impl_->static_snapshots[0].clone(),
        impl_->static_snapshots[1].clone(),
        impl_->static_snapshots[2].clone(),
        impl_->static_snapshots[3].clone(),
        impl_->static_snapshots[4].clone()};
  }

  {
    torch::NoGradGuard no_grad;
    for (size_t k = 0; k < 6; ++k) {
      impl_->static_inputs[k].copy_(inputs[k]);
    }
  }
  impl_->fwd_graph.replay();
  ++impl_->replay_seq;
  return SparseGraphEvalResult{
      impl_->static_outputs_diff[0].clone(),
      impl_->static_outputs_diff[1].clone(),
      impl_->static_outputs_diff[2].clone(),
      impl_->static_outputs_diff[3].clone(),
      impl_->static_outputs_diff[4].clone(),
      impl_->static_outputs_diff[5].clone(),
      impl_->static_snapshots[0].clone(),
      impl_->static_snapshots[1].clone(),
      impl_->static_snapshots[2].clone(),
      impl_->static_snapshots[3].clone(),
      impl_->static_snapshots[4].clone()};
}

#else

struct SparseTimingCudaGraph::Impl {};

SparseTimingCudaGraph::~SparseTimingCudaGraph() = default;

std::optional<SparseGraphEvalResult> SparseTimingCudaGraph::run(
    const SparseGraphKey&,
    const std::array<torch::Tensor, 6>&,
    bool,
    const SparseGraphCoreFn&) {
  return std::nullopt;
}

#endif

}  // namespace ecc_placeopt::ops
