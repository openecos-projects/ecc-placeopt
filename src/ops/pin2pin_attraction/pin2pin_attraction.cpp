// pin2pin_attraction.py/.cpp: CPU sequential pair accumulation. The original
// dictionary is installed in sorted key order by the packed production owner.

#include <ecc_placeopt/ops/pin2pin_attraction/pin2pin_attraction.h>

#if ECC_PLACEOPT_HAS_CUDA
namespace DreamPlaceCuda {
std::vector<at::Tensor> pin2pin_attraction_forward(at::Tensor, at::Tensor, at::Tensor);
at::Tensor pin2pin_attraction_backward(at::Tensor, at::Tensor, at::Tensor, at::Tensor);
}
#endif

namespace ecc_placeopt::ops {
namespace {

template <typename T>
T attraction(const T* x, const T* y, const int64_t* keys, const double* weights, int64_t count,
    const T* upstream = nullptr, T* gx = nullptr, T* gy = nullptr) {
  T total = 0;
  for (int64_t i = 0; i < count; ++i) {
    const auto source = keys[2*i], sink = keys[2*i+1];
    // py::cast<float> is part of the original double-coordinate CPU contract.
    const T weight = static_cast<float>(weights[i]);
    const T dx = x[source] - x[sink], dy = y[source] - y[sink];
    if (upstream) {
      const T grad_x = 2 * (*upstream) * weight * dx, grad_y = 2 * (*upstream) * weight * dy;
      gx[source] += grad_x; gy[source] += grad_y;
      gx[sink] -= grad_x; gy[sink] -= grad_y;
    } else total += weight * (dx * dx + dy * dy);
  }
  return total;
}

struct Pin2PinAttractionFunction : torch::autograd::Function<Pin2PinAttractionFunction> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& pos,
      const torch::Tensor& mask, const torch::Tensor& keys, const torch::Tensor& weights) {
    TORCH_CHECK(pos.dim() == 1 && pos.numel() % 2 == 0 && pos.is_contiguous(), "pin2pin attraction expects flat contiguous pin positions");
#if ECC_PLACEOPT_HAS_CUDA
    if (pos.is_cuda()) {
      auto pairs = keys.to(pos.device(), torch::kInt).flatten().contiguous();
      auto device_weights = weights.to(pos.options()).contiguous();
      ctx->save_for_backward({pos, mask, pairs, device_weights});
      ctx->saved_data["cuda"] = true;
      return DreamPlaceCuda::pin2pin_attraction_forward(pos, pairs, device_weights).at(0);
    }
#endif
    ctx->saved_data["cuda"] = false;
    ctx->saved_data["pos"] = pos.detach(); ctx->saved_data["mask"] = mask;
    ctx->saved_data["keys"] = keys; ctx->saved_data["weights"] = weights;
    auto output = torch::zeros({}, pos.options());
    const auto n = pos.numel() / 2;
    AT_DISPATCH_FLOATING_TYPES(pos.scalar_type(), "pin2pin_attraction_forward", [&] {
      auto* data = pos.const_data_ptr<scalar_t>();
      output = torch::scalar_tensor(attraction(data, data + n, keys.const_data_ptr<int64_t>(),
        weights.const_data_ptr<double>(), weights.numel()), pos.options());
    });
    return output;
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list grad) {
#if ECC_PLACEOPT_HAS_CUDA
    if (ctx->saved_data.at("cuda").toBool()) {
      auto saved = ctx->get_saved_variables();
      auto output = DreamPlaceCuda::pin2pin_attraction_backward(grad[0].contiguous(), saved[0], saved[2], saved[3]);
      const auto n = output.numel() / 2;
      output.slice(0, 0, n).masked_fill_(saved[1], 0.);
      output.slice(0, n).masked_fill_(saved[1], 0.);
      return {output, {}, {}, {}};
    }
#endif
    const auto& saved = ctx->saved_data;
    auto pos = saved.at("pos").toTensor(), keys = saved.at("keys").toTensor(), weights = saved.at("weights").toTensor();
    auto output = torch::zeros_like(pos), upstream = grad[0].contiguous();
    const auto n = pos.numel() / 2;
    AT_DISPATCH_FLOATING_TYPES(pos.scalar_type(), "pin2pin_attraction_backward", [&] {
      const auto* data = pos.const_data_ptr<scalar_t>();
      auto* result = output.data_ptr<scalar_t>();
      attraction(data, data + n, keys.const_data_ptr<int64_t>(), weights.const_data_ptr<double>(), weights.numel(),
        upstream.const_data_ptr<scalar_t>(), result, result + n);
    });
    auto mask = saved.at("mask").toTensor();
    output.slice(0, 0, n).masked_fill_(mask, 0.); output.slice(0, n).masked_fill_(mask, 0.);
    return {output, {}, {}, {}};
  }
};
}  // namespace

Pin2PinAttraction::Pin2PinAttraction(torch::Tensor pin_mask, std::shared_ptr<PinPairWeights> state)
    : pin_mask_(std::move(pin_mask)), state_(std::move(state)) {}

torch::Tensor Pin2PinAttraction::forward(const torch::Tensor& pin_pos) const {
  return Pin2PinAttractionFunction::apply(pin_pos.view({pin_pos.numel()}), pin_mask_, state_->pair_keys, state_->pair_weights);
}

}  // namespace ecc_placeopt::ops
