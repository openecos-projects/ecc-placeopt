#pragma once

#include <c10/util/intrusive_ptr.h>
#include <optional>
#include "utility/src/torch.h"

// Validate integer domains before entering OpenMP: exceptions may not escape a
// parallel region. Metadata is small and immutable during each native call.
inline void checkCpuArcIndices(const at::Tensor& arcs, int64_t pins) {
  TORCH_CHECK(arcs.dim() == 2 && arcs.size(1) >= 2 && pins >= 0, "timing arc shape mismatch");
  const auto* ids = arcs.data_ptr<int64_t>();
  for (int64_t row = 0; row < arcs.size(0); ++row) {
    for (int col = 0; col < 2; ++col) {
      const auto pin = ids[row * arcs.size(1) + col];
      TORCH_CHECK(pin >= 0 && pin < pins, "timing arc pin out of range");
    }
  }
}

inline void checkCpuLutRowIndices(const at::Tensor& index, int64_t rows) {
  const auto* ids = index.data_ptr<int64_t>();
  const auto stride = index.stride(0);
  const auto count = index.numel();
  for (int64_t i = 0; i < count; ++i) {
    const auto id = ids[i * stride];
    TORCH_CHECK(id >= -rows && id < rows, "timing LUT row out of range");
  }
}

inline void checkCpuLutTableDims(const at::Tensor& trans,
    const at::Tensor& caps, const at::Tensor& values, const at::Tensor& nt, const at::Tensor& nc) {
  struct ValidatedLutKey {
    c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl> nt_owner;
    c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl> nc_owner;
    const int64_t* nt_ptr = nullptr;
    const int64_t* nc_ptr = nullptr;
    uint32_t nt_version = 0;
    uint32_t nc_version = 0;
    int64_t rows = -1;
    int64_t trans_cols = -1;
    int64_t caps_cols = -1;
    int64_t val_cols = -1;
  };
  thread_local std::optional<ValidatedLutKey> cache[8];
  thread_local int cache_slot = 0;

  TORCH_CHECK(trans.dim() >= 2 && caps.dim() >= 2 && values.dim() >= 2,
              "timing LUT tensor shape mismatch");
  const auto rows = values.size(0);
  TORCH_CHECK(trans.size(0) == rows && caps.size(0) == rows,
              "timing LUT axis row count mismatch");
  TORCH_CHECK(nt.scalar_type() == torch::kLong && nc.scalar_type() == torch::kLong &&
                  nt.is_contiguous() && nc.is_contiguous() &&
                  nt.numel() >= rows && nc.numel() >= rows,
              "timing LUT axis dimension tensor must be contiguous int64 with at least rows elements");
  const auto* td = nt.data_ptr<int64_t>();
  const auto* cd = nc.data_ptr<int64_t>();
  const auto trans_cols = trans.size(1);
  const auto caps_cols = caps.size(1);
  const auto val_cols = values.size(1);

  const bool cacheable = !nt.is_inference() && !nc.is_inference() &&
                         nt.storage().allocator() != nullptr &&
                         nc.storage().allocator() != nullptr;
  const at::TensorBase* nt_owner = &nt;
  const at::TensorBase* nc_owner = &nc;
  uint32_t nt_ver = 0;
  uint32_t nc_ver = 0;
  if (cacheable) {
    while (nt_owner->is_view()) nt_owner = &nt_owner->_base();
    while (nc_owner->is_view()) nc_owner = &nc_owner->_base();
    nt_ver = nt.unsafeGetTensorImpl()->version_counter().current_version();
    nc_ver = nc.unsafeGetTensorImpl()->version_counter().current_version();
    for (const auto& opt_entry : cache) {
      if (!opt_entry) continue;
      const auto& entry = *opt_entry;
      auto nt_locked = entry.nt_owner.lock();
      auto nc_locked = entry.nc_owner.lock();
      if (nt_locked && nc_locked &&
          nt_locked.get() == nt_owner->unsafeGetTensorImpl() &&
          nc_locked.get() == nc_owner->unsafeGetTensorImpl() &&
          entry.nt_ptr == td && entry.nc_ptr == cd &&
          entry.nt_version == nt_ver && entry.nc_version == nc_ver &&
          entry.rows == rows && entry.trans_cols == trans_cols &&
          entry.caps_cols == caps_cols && entry.val_cols == val_cols) {
        return;
      }
    }
  }

  for (int64_t row = 0; row < rows; ++row) {
    TORCH_CHECK(td[row] >= 0 && td[row] <= trans_cols && cd[row] >= 0 && cd[row] <= caps_cols,
                "timing LUT axis dimension out of range");
    const auto count = std::max<int64_t>(td[row], 1) * std::max<int64_t>(cd[row], 1);
    TORCH_CHECK((td[row] == 0 && cd[row] == 0) || count <= val_cols,
                "timing LUT value dimension out of range");
  }
  if (cacheable) {
    cache[cache_slot].emplace(ValidatedLutKey{
        c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>(
            nt_owner->getIntrusivePtr()),
        c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>(
            nc_owner->getIntrusivePtr()),
        td, cd, nt_ver, nc_ver, rows, trans_cols, caps_cols, val_cols});
    cache_slot = (cache_slot + 1) & 7;
  }
}

inline void checkCpuLutRows(const at::Tensor& index, const at::Tensor& trans,
    const at::Tensor& caps, const at::Tensor& values, const at::Tensor& nt, const at::Tensor& nc) {
  checkCpuLutRowIndices(index, values.size(0));
  checkCpuLutTableDims(trans, caps, values, nt, nc);
}

inline void checkCpuTargetLutRows(
    const at::Tensor& target_arc_ids, const at::Tensor& valid_arcs, int64_t row_count) {
  const auto* targets = target_arc_ids.data_ptr<int64_t>();
  const auto* valid = valid_arcs.data_ptr<bool>();
  const auto total = target_arc_ids.numel();
  for (int64_t i = 0; i < total; ++i) {
    if (valid[i]) {
      TORCH_CHECK(targets[i] >= 0 && targets[i] < row_count,
                  "cell action target row is out of range");
    }
  }
}
