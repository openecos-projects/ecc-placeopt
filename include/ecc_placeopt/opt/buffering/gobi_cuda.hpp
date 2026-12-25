// SPDX-License-Identifier: Apache-2.0
// Standalone GPU GOBI buffering kernel backend (compiled with CUDA --fmad=false).
#pragma once

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ecc_placeopt::opt::gobi {

constexpr bool USING_PREDICTIVE_PRUNING = false;
constexpr double INF = 1e20;
constexpr double scale = 1e15;  // s -> fs
constexpr bool DEBUG = false;

#define ECC_GOBI_CUDA_CHECK(call)                                                       \
  do {                                                                                  \
    cudaError_t err = call;                                                             \
    if (err != cudaSuccess) {                                                           \
      throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(err));        \
    }                                                                                   \
  } while (0)

struct Buffer {
  double rb = 0.0;
  double cb = 0.0;
  double tb = 0.0;
};

struct BufferResult {
  int node_id = -1;
  int buffer_type = -1;
};

struct LevelMeta {
  int start_node = -1;
  int end_node = -1;
  int sink_count = 0;
  int wire_count = 0;
  int junc_count = 0;

  int size() const { return end_node - start_node; }
};

struct HostNode {
  double x = 0.0;
  double y = 0.0;
  int old_id = 0;
  int new_id = 0;
  int type = -1;  // -1:DUMMY, 0:SINK, 1:WIRE, 2:JUNCTION
  int depth = 0;
  int level = 0;
  double cap = 0.0;
  double rat_or_res = 0.0;
  int left_old = 0;
  int right_old = 0;
  int context_id = -1;
};

struct HostGraph {
  std::vector<int> type;
  std::vector<int> left;
  std::vector<int> right;
  std::vector<double> cap;
  std::vector<double> rat_or_res;

  std::vector<int> root;
  std::vector<int> root_level;
  int num_nodes = 0;
  std::vector<int> context_id;
  std::vector<LevelMeta> level_metas;
  int global_max_level = 0;
  std::vector<HostNode> all_nodes;

  void resize(int n) {
    num_nodes = n;
    type.resize(static_cast<size_t>(n));
    left.resize(static_cast<size_t>(n));
    right.resize(static_cast<size_t>(n));
    cap.resize(static_cast<size_t>(n));
    rat_or_res.resize(static_cast<size_t>(n));
  }
};

struct Result {
  double slack = 0.0;
  std::vector<BufferResult> inserted_buffers;
};

struct CudaContext {
  std::vector<std::shared_ptr<Result>> results;
  std::shared_ptr<const std::vector<Buffer>> buffer_library;
  std::vector<double> h_driver_res;
  std::shared_ptr<HostGraph> h_graph;
};

bool gobiCudaAvailable();
void gobiCudaSolve(const CudaContext& context);

}  // namespace ecc_placeopt::opt::gobi
