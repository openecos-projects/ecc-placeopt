// cell_modeling_op.py: native CPU autograd adapters. Extension discovery and
// Python import fallback disappear; the original computation unit is linked.
#include <ecc_placeopt/ops/cell_modeling/cell_modeling_op.h>
#include <ecc_placeopt/device_dispatch.h>

#include <algorithm>
#include <cctype>

namespace DreamPlace {
at::Tensor cell_modeling_poly12_forward(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
std::vector<at::Tensor> cell_modeling_poly12_backward(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor);
at::Tensor cell_modeling_piecewise_size_forward(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t);
std::vector<at::Tensor> cell_modeling_piecewise_size_backward(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t);
}  // namespace DreamPlace
#if ECC_PLACEOPT_HAS_CUDA
namespace DreamPlaceCuda {
at::Tensor cell_modeling_poly12_forward(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
std::vector<at::Tensor> cell_modeling_poly12_backward(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor);
at::Tensor cell_modeling_piecewise_size_forward(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t);
std::vector<at::Tensor> cell_modeling_piecewise_size_backward(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t);
}  // namespace DreamPlaceCuda
#endif

namespace ecc_placeopt::ops {
namespace {
struct PiecewiseSizeBackendProfile {
  int64_t forward_calls = 0, backward_calls = 0;
};
PiecewiseSizeBackendProfile backend_profile;

class Poly12Function : public torch::autograd::Function<Poly12Function> {
 public:
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, torch::Tensor coeff, torch::Tensor main_id,
      torch::Tensor arc_offset, torch::Tensor vt, torch::Tensor size, torch::Tensor slew, torch::Tensor cap) {
    coeff = coeff.contiguous(); main_id = main_id.to(torch::kLong).contiguous(); arc_offset = arc_offset.to(torch::kLong).contiguous();
    vt = vt.contiguous(); size = size.contiguous(); slew = slew.contiguous(); cap = cap.contiguous();
    auto output = ECC_PLACEOPT_DISPATCH(coeff, cell_modeling_poly12_forward, coeff, main_id, arc_offset, vt, size, slew, cap);
    ctx->save_for_backward({coeff, main_id, arc_offset, vt, size, slew, cap});
    return output;
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list gradients) {
    auto saved = ctx->get_saved_variables();
    auto grads = ECC_PLACEOPT_DISPATCH(saved[0], cell_modeling_poly12_backward, gradients[0].contiguous(), saved[0], saved[1], saved[2], saved[3], saved[4], saved[5], saved[6]);
    return {torch::Tensor(), torch::Tensor(), torch::Tensor(), grads[0], grads[1], grads[2], grads[3]};
  }
};

class PiecewiseSizeFunction : public torch::autograd::Function<PiecewiseSizeFunction> {
 public:
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, torch::Tensor sizes, torch::Tensor arcs, torch::Tensor counts,
      torch::Tensor trans_tables, torch::Tensor cap_tables, torch::Tensor lut_values, torch::Tensor trans_dims, torch::Tensor cap_dims,
      torch::Tensor size, torch::Tensor slew, torch::Tensor cap, int64_t boundary_mode) {
    sizes = sizes.contiguous(); arcs = arcs.to(torch::kLong).contiguous(); counts = counts.to(torch::kLong).contiguous();
    trans_tables = trans_tables.contiguous(); cap_tables = cap_tables.contiguous(); lut_values = lut_values.contiguous();
    trans_dims = trans_dims.to(torch::kLong).contiguous(); cap_dims = cap_dims.to(torch::kLong).contiguous();
    size = size.contiguous(); slew = slew.contiguous(); cap = cap.contiguous();
    ++backend_profile.forward_calls;
    auto output = ECC_PLACEOPT_DISPATCH(size, cell_modeling_piecewise_size_forward, sizes, arcs, counts, trans_tables, cap_tables, lut_values,
      trans_dims, cap_dims, size, slew, cap, boundary_mode);
    ctx->save_for_backward({sizes, arcs, counts, trans_tables, cap_tables, lut_values, trans_dims, cap_dims, size, slew, cap});
    ctx->saved_data["boundary_mode"] = boundary_mode;
    return output;
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list gradients) {
    const auto s = ctx->get_saved_variables();
    const int64_t mask = (ctx->needs_input_grad(8) ? 1 : 0) | (ctx->needs_input_grad(9) ? 2 : 0)
      | (ctx->needs_input_grad(10) ? 4 : 0) | (ctx->needs_input_grad(5) ? 8 : 0);
    ++backend_profile.backward_calls;
    auto grads = ECC_PLACEOPT_DISPATCH(s[8], cell_modeling_piecewise_size_backward, gradients[0].contiguous(), s[0], s[1], s[2], s[3], s[4], s[5],
      s[6], s[7], s[8], s[9], s[10], ctx->saved_data.at("boundary_mode").toInt(), mask);
    torch::autograd::variable_list result(12);
    if (mask & 8) result[5] = grads[3];
    if (mask & 1) result[8] = grads[0];
    if (mask & 2) result[9] = grads[1];
    if (mask & 4) result[10] = grads[2];
    return result;
  }
};
}  // namespace

torch::Tensor poly12_forward(torch::Tensor coeff, torch::Tensor main_id, torch::Tensor arc_offset,
    torch::Tensor vt, torch::Tensor size, torch::Tensor slew, torch::Tensor cap) {
  return Poly12Function::apply(coeff, main_id, arc_offset, vt, size, slew, cap);
}

torch::Tensor piecewise_size_forward(torch::Tensor sizes, torch::Tensor arcs, torch::Tensor counts,
    torch::Tensor trans_tables, torch::Tensor cap_tables, torch::Tensor lut_values, torch::Tensor trans_dims, torch::Tensor cap_dims,
    torch::Tensor size, torch::Tensor slew, torch::Tensor cap, const std::string& boundary_mode) {
  std::string mode = boundary_mode.empty() ? "extrapolate" : boundary_mode;
  auto b = std::find_if_not(mode.begin(), mode.end(), [](unsigned char c) { return std::isspace(c); });
  auto e = std::find_if_not(mode.rbegin(), mode.rend(), [](unsigned char c) { return std::isspace(c); }).base();
  mode = b < e ? std::string(b, e) : std::string();
  std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char c) { return std::tolower(c); });
  TORCH_CHECK(mode == "clamp" || mode == "extrapolate", "unsupported cell_model_lut_boundary_mode: ", mode);
  return PiecewiseSizeFunction::apply(sizes, arcs, counts, trans_tables, cap_tables, lut_values, trans_dims, cap_dims,
    size, slew, cap, int64_t{mode == "clamp" ? 0 : 1});
}

void reset_piecewise_size_backend_profile() { backend_profile = {}; }
Params::Json get_piecewise_size_backend_profile() {
  return {{"piecewise_size_native_op", "default_on"}, {"piecewise_size_forward_backend", backend_profile.forward_calls ? "cpp" : "not_called"},
    {"piecewise_size_backward_backend", backend_profile.backward_calls ? "cpp" : "not_called"},
    {"piecewise_size_forward_calls", backend_profile.forward_calls}, {"piecewise_size_backward_calls", backend_profile.backward_calls}};
}
}  // namespace ecc_placeopt::ops
