// SPDX-License-Identifier: Apache-2.0
// CPU reference implementation of vgCpuSolve (always built) plus CPU fallback
// stubs for vgCudaAvailable/vgCudaSelect/vgCudaSolve when CUDA is disabled.
#include "ecc_placeopt/opt/buffering/vg_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ecc_placeopt::opt {

VgCudaForestResult vgCpuSolve(const std::vector<VgCudaNode>& nodes,
                              const std::vector<VgCudaBuffer>& buffers,
                              const std::vector<int>& roots,
                              const std::vector<double>& driver_resistance) {
  if (roots.size() != driver_resistance.size()) {
    throw std::invalid_argument("invalid VG CPU forest dimensions");
  }
  VgCudaForestResult result;
  result.frontiers.resize(nodes.size());
  if (nodes.empty()) return result;

  const int num_bufs = static_cast<int>(buffers.size());
  for (size_t id = 0; id < nodes.size(); ++id) {
    const auto& n = nodes[id];
    std::vector<VgCudaCandidate> raw;
    if (n.type == VgCudaNodeType::load) {
      VgCudaCandidate c;
      c.node = static_cast<int>(id);
      c.order = 0;
      c.cap = n.cap;
      c.slack = n.required;
      raw.push_back(c);
    } else if (n.type == VgCudaNodeType::wire) {
      const auto& lf = result.frontiers[static_cast<size_t>(n.left)];
      raw.reserve(lf.size() * static_cast<size_t>(num_bufs + 1));
      int order = 0;
      for (size_t li = 0; li < lf.size(); ++li) {
        const auto& child = lf[li];
        for (int bi = -1; bi < num_bufs; ++bi) {
          VgCudaCandidate c;
          c.node = static_cast<int>(id);
          c.order = order++;
          c.left = static_cast<int>(li);
          c.buffer = bi;
          c.cap = child.cap + n.cap;
          c.slack = child.slack - n.resistance * (child.cap + n.cap / 2.0);
          c.buffers = child.buffers;
          if (bi >= 0) {
            const auto& buf = buffers[static_cast<size_t>(bi)];
            c.slack -= buf.intrinsic + buf.resistance * c.cap;
            c.cap = buf.cap;
            ++c.buffers;
          }
          raw.push_back(c);
        }
      }
    } else {
      const auto& lf = result.frontiers[static_cast<size_t>(n.left)];
      const auto& rf = result.frontiers[static_cast<size_t>(n.right)];
      raw.reserve(lf.size() * rf.size());
      int order = 0;
      for (size_t li = 0; li < lf.size(); ++li) {
        for (size_t ri = 0; ri < rf.size(); ++ri) {
          VgCudaCandidate c;
          c.node = static_cast<int>(id);
          c.order = order++;
          c.left = static_cast<int>(li);
          c.right = static_cast<int>(ri);
          c.cap = lf[li].cap + rf[ri].cap;
          c.slack = std::min(lf[li].slack, rf[ri].slack);
          c.buffers = lf[li].buffers + rf[ri].buffers;
          raw.push_back(c);
        }
      }
    }

    std::stable_sort(raw.begin(), raw.end(),
                     [](const VgCudaCandidate& a, const VgCudaCandidate& b) {
                       return a.cap != b.cap ? a.cap < b.cap : a.slack > b.slack;
                     });
    VgCudaCandidate preserve = raw[0];
    for (size_t i = 1; i < raw.size(); ++i) {
      if (raw[i].buffers > preserve.buffers ||
          (raw[i].buffers == preserve.buffers && raw[i].order < preserve.order)) {
        preserve = raw[i];
      }
    }
    std::vector<VgCudaCandidate> pruned;
    pruned.reserve(raw.size());
    bool preserved = false;
    double best = -std::numeric_limits<double>::infinity();
    for (const auto& c : raw) {
      if (c.slack > best + 1e-18) {
        best = c.slack;
        preserved |= (c.order == preserve.order);
        pruned.push_back(c);
      }
    }
    if (!preserved) {
      pruned.push_back(preserve);
    }
    result.frontiers[id] = std::move(pruned);
  }

  result.selected.assign(roots.size(), -1);
  for (size_t r = 0; r < roots.size(); ++r) {
    const auto& front = result.frontiers[static_cast<size_t>(roots[r])];
    const double res = driver_resistance[r];
    double best_score = -std::numeric_limits<double>::infinity();
    int best_idx = -1;
    for (size_t i = 0; i < front.size(); ++i) {
      if (front[i].buffers == 0) continue;
      const double score = front[i].slack - res * front[i].cap;
      if (score > best_score) {
        best_score = score;
        best_idx = static_cast<int>(i);
      }
    }
    result.selected[r] = best_idx;
  }
  return result;
}

#if !defined(ECC_PLACEOPT_HAS_OPT_CUDA) || !ECC_PLACEOPT_HAS_OPT_CUDA
bool vgCudaAvailable() { return false; }

std::vector<int> vgCudaSelect(const std::vector<int>&, const std::vector<double>&,
                              const std::vector<double>&, const std::vector<unsigned>&,
                              const std::vector<double>& driver_resistance) {
  return std::vector<int>(driver_resistance.size(), -1);
}

VgCudaForestResult vgCudaSolve(const std::vector<VgCudaNode>&,
                               const std::vector<VgCudaBuffer>&,
                               const std::vector<int>&,
                               const std::vector<double>&, size_t) {
  throw std::runtime_error("VG CUDA backend is not built");
}
#endif

}  // namespace ecc_placeopt::opt
