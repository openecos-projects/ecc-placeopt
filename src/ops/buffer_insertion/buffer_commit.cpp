// Projection of the recovered virtual candidate state to typed ECC-Tools
// BufferAction records (P7.4 flow owner boundary).

#include <ecc_placeopt/ops/buffer_insertion/buffer_commit.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace ecc_placeopt::ops {
namespace {

// Small self-contained SHA-256 implementation keeps the native core free of a
// new crypto link dependency.  The routine is only used for request identity.
class Sha256 {
 public:
  Sha256() { reset(); }
  void update(const std::string& input) { update(reinterpret_cast<const uint8_t*>(input.data()), input.size()); }
  std::string finish() {
    const uint64_t bits = bit_count_;
    uint8_t one = 0x80;
    update(&one, 1);
    uint8_t zero = 0;
    while (buffer_size_ != 56) update(&zero, 1);
    std::array<uint8_t, 8> length{};
    for (int i = 0; i < 8; ++i) length[7 - i] = static_cast<uint8_t>(bits >> (i * 8));
    update(length.data(), length.size());
    std::ostringstream stream;
    stream << std::hex << std::setfill('0');
    for (const auto word : state_) stream << std::setw(8) << word;
    return stream.str();
  }

 private:
  static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }
  static uint32_t choose(uint32_t x, uint32_t y, uint32_t z) { return (x & y) ^ (~x & z); }
  static uint32_t majority(uint32_t x, uint32_t y, uint32_t z) { return (x & y) ^ (x & z) ^ (y & z); }
  void reset() {
    state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    bit_count_ = 0; buffer_size_ = 0;
  }
  void update(const uint8_t* data, size_t size) {
    bit_count_ += static_cast<uint64_t>(size) * 8;
    while (size) {
      const auto take = std::min(size, buffer_.size() - buffer_size_);
      std::copy(data, data + take, buffer_.begin() + buffer_size_);
      data += take; size -= take; buffer_size_ += take;
      if (buffer_size_ == buffer_.size()) { transform(); buffer_size_ = 0; }
    }
  }
  void transform() {
    static constexpr std::array<uint32_t, 64> k = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
        0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
        0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
        0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
        0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    std::array<uint32_t, 64> w{};
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(buffer_[4 * i]) << 24) |
             (static_cast<uint32_t>(buffer_[4 * i + 1]) << 16) |
             (static_cast<uint32_t>(buffer_[4 * i + 2]) << 8) | buffer_[4 * i + 3];
    }
    for (int i = 16; i < 64; ++i) {
      const auto s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const auto s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
      const auto s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const auto temp1 = h + s1 + choose(e, f, g) + k[i] + w[i];
      const auto s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const auto temp2 = s0 + majority(a, b, c);
      h = g; g = f; f = e; e = d + temp1; d = c; c = b; b = a; a = temp1 + temp2;
    }
    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
  }
  std::array<uint32_t, 8> state_{};
  std::array<uint8_t, 64> buffer_{};
  uint64_t bit_count_ = 0;
  size_t buffer_size_ = 0;
};

nlohmann::json action_json(const python_interface::BufferAction& action) {
  // Keys are inserted in lexical order, matching the sort_keys=True contract
  // used by the Python request owner.
  nlohmann::json out = nlohmann::json::object();
  out["action_kind"] = action.action_kind;
  out["buffer_master_name"] = action.buffer_master_name;
  out["driver_pin_name"] = action.driver_pin_name;
  out["load_pin_names"] = action.load_pin_names;
  out["net_name"] = action.net_name;
  out["segment_child_node_id"] = action.segment_child_node_id;
  out["segment_parent_node_id"] = action.segment_parent_node_id;
  out["segment_split_ratio"] = action.segment_split_ratio;
  out["segment_tree_depth"] = action.segment_tree_depth;
  out["x"] = action.x ? nlohmann::json(*action.x) : nlohmann::json(nullptr);
  out["y"] = action.y ? nlohmann::json(*action.y) : nlohmann::json(nullptr);
  return out;
}

const std::string& pin_name(const std::vector<std::string>& names, int64_t pin) {
  if (pin < 0 || pin >= static_cast<int64_t>(names.size())) {
    throw std::invalid_argument("buffer commit request has an out-of-range pin id");
  }
  return names[static_cast<size_t>(pin)];
}

}  // namespace

std::string buffer_commit_action_digest(const std::vector<python_interface::BufferAction>& actions) {
  nlohmann::json payload = nlohmann::json::array();
  for (const auto& action : actions) payload.push_back(action_json(action));
  Sha256 hash;
  hash.update(payload.dump(-1, ' ', false));
  return hash.finish();
}

BufferCommitRequest build_buffer_commit_request(
    const CandidateSet& candidates, const BufferState& state,
    const BufferDriveLibrary& drive_library, const torch::Tensor& candidate_ids,
    const std::vector<std::string>& pin_names, int64_t iteration,
    const std::string& reason, bool commit_enabled) {
  TORCH_CHECK(state.activation.defined() && state.activation.dim() == 2,
              "buffer commit projection needs typed activation");
  TORCH_CHECK(candidate_ids.dim() == 1 && candidate_ids.numel() == state.activation.size(0),
              "buffer commit candidate id shape mismatch");
  const auto ids = candidate_ids.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto activation = state.activation.detach().cpu();
  const auto active = (activation.sum(1) == 1.).contiguous();
  const auto cand_net_idx =
      candidates.candidate_net_index.detach().to(torch::kCPU, torch::kLong).contiguous();
  const int64_t* ids_ptr = ids.data_ptr<int64_t>();
  const bool* active_ptr = active.data_ptr<bool>();
  const int64_t* cand_net_idx_ptr = cand_net_idx.data_ptr<int64_t>();

  std::unordered_map<int64_t, size_t> candidate_row;
  candidate_row.reserve(candidates.candidates.size() * 2u + 4u);
  for (size_t row = 0; row < candidates.candidates.size(); ++row) {
    candidate_row.emplace(candidates.candidates[row].candidate_id, row);
  }

  // Lazy resolver for high-fanout candidates whose `downstream_pin_ids` were deferred
  // during `build_candidate_set` to prevent O(F^2) time and multi-GB RAM blowups.
  bool packed_ready = false;
  torch::Tensor p_edge_start, p_flat_pin_to, p_cand_node, p_sink_node, p_sink_pin;
  const int64_t* p_edge_start_ptr = nullptr;
  const int64_t* p_flat_pin_to_ptr = nullptr;
  const int64_t* p_cand_node_ptr = nullptr;
  int64_t p_node_count = 0;
  std::unordered_map<int64_t, std::vector<int64_t>> p_sinks_by_node;
  auto resolve_packed_downstream = [&](int64_t cand_id) -> std::vector<int64_t> {
    if (!packed_ready) {
      const auto& pk = candidates.packed;
      TORCH_CHECK(pk.edge_start.defined() && pk.flat_pin_to.defined() &&
                      pk.candidate_node_id.defined() && pk.sink_node_id.defined() &&
                      pk.sink_pin_id.defined(),
                  "active candidate has deferred downstream pins but packed topology is unavailable");
      p_edge_start = pk.edge_start.detach().to(torch::kCPU, torch::kLong).contiguous();
      p_flat_pin_to = pk.flat_pin_to.detach().to(torch::kCPU, torch::kLong).contiguous();
      p_cand_node = pk.candidate_node_id.detach().to(torch::kCPU, torch::kLong).contiguous();
      p_sink_node = pk.sink_node_id.detach().to(torch::kCPU, torch::kLong).contiguous();
      p_sink_pin = pk.sink_pin_id.detach().to(torch::kCPU, torch::kLong).contiguous();
      p_edge_start_ptr = p_edge_start.data_ptr<int64_t>();
      p_flat_pin_to_ptr = p_flat_pin_to.data_ptr<int64_t>();
      p_cand_node_ptr = p_cand_node.data_ptr<int64_t>();
      p_node_count = p_edge_start.numel() - 1;
      const int64_t* sn_ptr = p_sink_node.data_ptr<int64_t>();
      const int64_t* sp_ptr = p_sink_pin.data_ptr<int64_t>();
      p_sinks_by_node.reserve(static_cast<size_t>(p_sink_node.numel()) * 2u + 4u);
      for (int64_t i = 0; i < p_sink_node.numel(); ++i) {
        p_sinks_by_node[sn_ptr[i]].push_back(sp_ptr[i]);
      }
      packed_ready = true;
    }
    TORCH_CHECK(cand_id >= 0 && cand_id < p_cand_node.numel(),
                "active candidate id out of packed candidate_node_id range");
    const int64_t root = p_cand_node_ptr[cand_id];
    std::vector<int64_t> found;
    if (root < 0 || root >= p_node_count) return found;
    std::vector<int64_t> stack{root};
    std::unordered_set<int64_t> visited;
    while (!stack.empty()) {
      const int64_t u = stack.back();
      stack.pop_back();
      if (!visited.insert(u).second) continue;
      if (auto sit = p_sinks_by_node.find(u); sit != p_sinks_by_node.end()) {
        found.insert(found.end(), sit->second.begin(), sit->second.end());
      }
      if (u >= 0 && u < p_node_count) {
        const int64_t eb = p_edge_start_ptr[u];
        const int64_t ee = p_edge_start_ptr[u + 1];
        for (int64_t e = eb; e < ee; ++e) stack.push_back(p_flat_pin_to_ptr[e]);
      }
    }
    std::sort(found.begin(), found.end());
    found.erase(std::unique(found.begin(), found.end()), found.end());
    return found;
  };

  BufferCommitRequest request;
  request.iteration = iteration;
  request.reason = reason;
  request.commit_enabled = commit_enabled;
  for (int64_t row = 0; row < ids.numel(); ++row) {
    if (!active_ptr[row]) continue;
    const auto id = ids_ptr[row];
    const auto candidate_it = candidate_row.find(id);
    TORCH_CHECK(candidate_it != candidate_row.end(), "active candidate id is absent from CandidateSet");
    const auto& candidate = candidates.candidates[candidate_it->second];
    const auto net_index = cand_net_idx_ptr[candidate_it->second];
    TORCH_CHECK(net_index >= 0 && net_index < static_cast<int64_t>(candidates.nets.size()),
                "active candidate compact net index is out of range");
    const auto& net = candidates.nets[static_cast<size_t>(net_index)];
    const auto drive = activation[row].argmax().item<int64_t>();
    TORCH_CHECK(drive >= 0 && drive < static_cast<int64_t>(drive_library.drives.size()),
                "active candidate drive type is out of range");
    const auto& library_drive = drive_library.drives[static_cast<size_t>(drive)];
    python_interface::BufferAction action;
    action.action_kind = "buffer_insert";
    action.net_name = net.net_name;
    action.driver_pin_name = net.driver_pin_name;
    action.buffer_master_name = library_drive.master_name;
    action.x = static_cast<int32_t>(candidate.x_dbu);
    action.y = static_cast<int32_t>(candidate.y_dbu);
    action.segment_tree_depth = static_cast<int32_t>(candidate.tree_depth);
    action.segment_parent_node_id = static_cast<int32_t>(candidate.parent_node_id);
    action.segment_child_node_id = static_cast<int32_t>(candidate.child_node_id);
    action.segment_split_ratio = candidate.split_ratio;
    if (!candidate.downstream_pin_ids.empty()) {
      action.load_pin_names.reserve(candidate.downstream_pin_ids.size());
      for (const auto pin : candidate.downstream_pin_ids) {
        action.load_pin_names.push_back(pin_name(pin_names, pin));
      }
    } else {
      const auto resolved = resolve_packed_downstream(candidate.candidate_id);
      action.load_pin_names.reserve(resolved.size());
      for (const auto pin : resolved) {
        action.load_pin_names.push_back(pin_name(pin_names, pin));
      }
    }
    TORCH_CHECK(!action.load_pin_names.empty(), "active candidate has no downstream load pins");
    request.actions.push_back(std::move(action));
  }
  // Commit upstream branches (shallower depth, larger sink partition, smaller split ratio) first
  // so downstream splits on the same branch stay on a single net when IDB mutates the topology.
  std::stable_sort(request.actions.begin(), request.actions.end(),
                   [](const python_interface::BufferAction& lhs, const python_interface::BufferAction& rhs) {
                     if (lhs.net_name != rhs.net_name) return lhs.net_name < rhs.net_name;
                     if (lhs.segment_tree_depth != rhs.segment_tree_depth) {
                       return lhs.segment_tree_depth < rhs.segment_tree_depth;
                     }
                     if (lhs.load_pin_names.size() != rhs.load_pin_names.size()) {
                       return lhs.load_pin_names.size() > rhs.load_pin_names.size();
                     }
                     if (lhs.segment_parent_node_id != rhs.segment_parent_node_id) {
                       return lhs.segment_parent_node_id < rhs.segment_parent_node_id;
                     }
                     if (lhs.segment_child_node_id != rhs.segment_child_node_id) {
                       return lhs.segment_child_node_id < rhs.segment_child_node_id;
                     }
                     return lhs.segment_split_ratio < rhs.segment_split_ratio;
                   });
  request.action_digest = buffer_commit_action_digest(request.actions);
  return request;
}

}  // namespace ecc_placeopt::ops
