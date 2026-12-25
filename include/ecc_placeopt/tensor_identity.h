#pragma once

#include <c10/util/intrusive_ptr.h>
#include <torch/torch.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <optional>
#include <vector>

namespace ecc_placeopt {

/// Returns a strictly monotonic process-wide 64-bit epoch token (never wraps in practice,
/// immune to pointer-reuse ABA bugs across destroyed objects).
inline uint64_t next_monotonic_epoch() {
  static std::atomic<uint64_t> counter{1};
  return counter.fetch_add(1, std::memory_order_relaxed);
}

/// Non-owning, ABA-safe identity token for a PyTorch tensor slice/view.
/// Holds an optional weak intrusive pointer to `TensorImpl` so recycled storage addresses
/// never collide with freed tensors and no device/host memory is retained.
struct TensorIdentity {
  std::optional<c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>> impl;
  uint32_t version = 0;
  int64_t storage_offset = 0;
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  torch::ScalarType dtype = torch::kFloat32;
  bool defined = false;

  static TensorIdentity capture(const torch::Tensor& t) {
    TensorIdentity id;
    if (!t.defined()) return id;
    const at::TensorBase* owner = &t;
    while (owner->is_view()) owner = &owner->_base();
    id.defined = true;
    id.impl.emplace(owner->getIntrusivePtr());
    id.version = t._version();
    id.storage_offset = t.storage_offset();
    id.sizes = t.sizes().vec();
    id.strides = t.strides().vec();
    id.dtype = t.scalar_type();
    return id;
  }

  bool matches(const torch::Tensor& t) const {
    if (defined != t.defined()) return false;
    if (!defined) return true;
    if (!impl) return false;
    const at::TensorBase* owner = &t;
    while (owner->is_view()) owner = &owner->_base();
    auto locked = impl->lock();
    const auto ts = t.sizes();
    const auto tst = t.strides();
    return locked && locked.get() == owner->unsafeGetTensorImpl()
           && version == t._version()
           && storage_offset == t.storage_offset()
           && dtype == t.scalar_type()
           && std::equal(sizes.begin(), sizes.end(), ts.begin(), ts.end())
           && std::equal(strides.begin(), strides.end(), tst.begin(), tst.end());
  }

  bool operator==(const TensorIdentity& other) const {
    if (defined != other.defined) return false;
    if (!defined) return true;
    if (!impl || !other.impl) return false;
    auto a = impl->lock();
    auto b = other.impl->lock();
    return a && b && a.get() == b.get()
           && version == other.version
           && storage_offset == other.storage_offset
           && dtype == other.dtype
           && sizes == other.sizes
           && strides == other.strides;
  }

  bool operator!=(const TensorIdentity& other) const { return !(*this == other); }
};

/// Zero-copy read-only host view of an integer tensor (`int64_t`).
/// References existing tensor storage directly when already CPU contiguous `kLong`;
/// materializes a single contiguous CPU copy only when needed.
struct HostInt64Span {
  torch::Tensor owner;
  const int64_t* data = nullptr;
  int64_t numel = 0;

  static HostInt64Span view(const torch::Tensor& t) {
    HostInt64Span span;
    if (!t.defined() || t.numel() == 0) return span;
    if (t.is_cpu() && t.scalar_type() == torch::kLong && t.is_contiguous()) {
      span.owner = t;
    } else {
      span.owner = t.detach().to(torch::kCPU, torch::kLong).contiguous();
    }
    span.data = span.owner.data_ptr<int64_t>();
    span.numel = span.owner.numel();
    return span;
  }

  int64_t operator[](int64_t idx) const { return data[idx]; }
  int64_t at(int64_t idx) const {
    TORCH_CHECK(idx >= 0 && idx < numel, "HostInt64Span index out of bounds: ", idx, " / ", numel);
    return data[idx];
  }
  const int64_t* begin() const { return data; }
  const int64_t* end() const { return data + numel; }
  bool empty() const { return numel == 0; }
};

}  // namespace ecc_placeopt
