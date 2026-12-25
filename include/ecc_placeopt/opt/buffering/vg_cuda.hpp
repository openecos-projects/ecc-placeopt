// SPDX-License-Identifier: Apache-2.0
// Standalone GPU Van Ginneken Pareto-frontier DP backend (compiled with
// CUDA --fmad=false for IEEE-754 bit-exact parity with CPU).
#pragma once

#include <cstddef>
#include <vector>

namespace ecc_placeopt::opt {

bool vgCudaAvailable();

std::vector<int> vgCudaSelect(const std::vector<int>& offsets,
                              const std::vector<double>& cap,
                              const std::vector<double>& slack,
                              const std::vector<unsigned>& buffer_count,
                              const std::vector<double>& driver_resistance);

enum class VgCudaNodeType { load, wire, junction };

struct VgCudaNode {
  VgCudaNodeType type = VgCudaNodeType::load;
  int left = -1;
  int right = -1;
  double cap = 0.0;
  double resistance = 0.0;
  double required = 0.0;
};

struct VgCudaBuffer {
  double cap = 0.0;
  double intrinsic = 0.0;
  double resistance = 0.0;
};

struct VgCudaCandidate {
  double cap = 0.0;
  double slack = 0.0;
  unsigned buffers = 0;
  int left = -1;
  int right = -1;
  int buffer = -1;
  int node = -1;
  int order = -1;
};

struct VgCudaForestResult {
  std::vector<std::vector<VgCudaCandidate>> frontiers;
  std::vector<int> selected;
};

/// Exact CPU reference implementation (IEEE-754 bit-equivalent to vgCudaSolve
/// when vg_cuda.cu is compiled with --fmad=false).
VgCudaForestResult vgCpuSolve(const std::vector<VgCudaNode>& nodes,
                              const std::vector<VgCudaBuffer>& buffers,
                              const std::vector<int>& roots,
                              const std::vector<double>& driver_resistance);

/// GPU Van Ginneken forest solver (throws if CUDA unavailable or budget exceeded).
VgCudaForestResult vgCudaSolve(const std::vector<VgCudaNode>& nodes,
                               const std::vector<VgCudaBuffer>& buffers,
                               const std::vector<int>& roots,
                               const std::vector<double>& driver_resistance,
                               size_t max_memory_bytes = size_t{512} * 1024 * 1024);

}  // namespace ecc_placeopt::opt
