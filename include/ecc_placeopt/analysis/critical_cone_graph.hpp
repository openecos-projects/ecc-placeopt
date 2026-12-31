// SPDX-License-Identifier: MIT
// Exact timing-arc CriticalConeGraph + scale-invariant Kirchoff-conserved dual
// multiplicity weights (Bonn-ROI + ecc-sizer CriticalConeGraph parity) +
// VirtualSlackGraph for wave-level arrival/required propagation.
#pragma once

#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::analysis {

/// Endpoint path-group stratum so structurally unfixable clock-gating (reg2icg)
/// or primary-output (reg2out) violations never starve register-to-register (reg2reg)
/// WNS proximity, slack bucketing, or probe budgets within the same clock domain.
enum class EndpointGroup : uint8_t {
  kReg2Reg = 0,  // FF / latch data pin (primary register-to-register metric)
  kReg2Icg = 1,  // Integrated clock-gating enable pin
  kReg2Out = 2,  // Primary output I/O port
};

static constexpr uint8_t kEpGroupMaskReg2Reg = 1u << 0;
static constexpr uint8_t kEpGroupMaskReg2Icg = 1u << 1;
static constexpr uint8_t kEpGroupMaskReg2Out = 1u << 2;

struct CriticalConeOptions {
  float target_slack_s = 0.0f;  // Target slack (0.0 for setup; >0 for over-target push)
  float band_width_s = std::numeric_limits<float>::infinity();
  double wns_weight = 1.0;      // lambda_W
  double tns_weight = 1.0;      // lambda_T
  uint32_t max_cone_pins = 65536;
  uint32_t fallback_max_paths = 256;  // Used only if allEndpointPins() is empty
  // Finite values select cumulative reverse slack-loss traversal.
  float max_backward_slack_loss_s = std::numeric_limits<float>::infinity();
  // With finite reverse loss, anchor the band to each (clock domain, endpoint group).
  bool per_group_band = false;
  // Optional separate target slack for kReg2Reg endpoints (NaN => inherit target_slack_s).
  // Allows positive-slack reg2reg cones to enter the graph even when reg2icg/reg2out < 0.
  float reg2reg_target_slack_s = std::numeric_limits<float>::quiet_NaN();
};

struct ConePinNode {
  ieco::PinId pin = ieco::kInvalidId;
  ieco::InstId inst = ieco::kInvalidId;  // kInvalidId for IO ports
  uint32_t clock_domain = 0;
  int32_t topo_level = 0;
  float arr_s = 0.0f;
  float req_s = 0.0f;
  float slack_s = 0.0f;     // Propagated slack for timing traversal
  float ep_slack_s = 0.0f;  // Local check slack when is_endpoint is true
  float a_side_s = -std::numeric_limits<float>::infinity();
  float r_side_s = std::numeric_limits<float>::infinity();
  double ep_mass = 0.0;      // TNS-saturation mass in [0, 1] (only for slack < 0)
  double fanout_flow = 0.0;  // Kirchoff-conserved endpoint flow F_out
  double fanin_flow = 0.0;   // Kirchoff-conserved startpoint flow F_in
  EndpointGroup ep_group = EndpointGroup::kReg2Reg;
  uint8_t ep_group_mask = 0;  // Bitmask of endpoint groups reachable from this pin
  float group_req_s[3] = {std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::infinity()};
  bool is_endpoint = false;
  bool is_neg_endpoint = false;
  bool is_startpoint = false;
  bool is_output_pin = false;
};

struct ConeArcEdge {
  uint32_t from_idx = 0;
  uint32_t to_idx = 0;
  float delay_s = 0.0f;
  bool is_wire = false;
  // Nonnegative margins for projecting deltas around measured pin times.
  float arrival_margin_s = 0.0f;
  float required_margin_s = 0.0f;
};

struct ConeInstInfo {
  ieco::InstId inst = ieco::kInvalidId;
  ieco::PinId worst_out_pin = ieco::kInvalidId;
  uint32_t worst_out_idx = std::numeric_limits<uint32_t>::max();
  std::vector<uint32_t> out_pin_indices;
  uint32_t clock_domain = 0;
  int32_t topo_level = 0;
  float orig_slack_s = 0.0f;
  double fanout_flow = 0.0;
  double fanin_flow = 0.0;
  double tns_share = 0.0;      // Normalized F_out / M_tot in [0, 1] (0 when E_neg empty)
  double wns_proximity = 0.0;  // exp((domain_wns - slack) / tau_dom) in (0, 1]
  double weight = 1.0;         // Composite dual weight W_g
  double hourglass_boost = 1.0;
  uint8_t slack_bucket = 2;    // 0 = WNS tail, 1 = near-critical, 2 = remaining cone
  uint8_t ep_group_mask = 0;   // Union of reachable endpoint groups across output pins
  // Conserved startpoint and endpoint mass. A launch pin still has a
  // meaningful priority when its fanin flow is zero.
  double queueWeight() const { return fanin_flow + 1.0 + fanout_flow; }
  bool feedsReg2Reg() const { return (ep_group_mask & kEpGroupMaskReg2Reg) != 0u; }
};

/// Input descriptor for direct synthetic DAG construction (also used by unit tests).
struct ExplicitConePinInput {
  ieco::PinId pin = ieco::kInvalidId;
  ieco::InstId inst = ieco::kInvalidId;
  uint32_t clock_domain = 0;
  float arr_s = 0.0f;
  float req_s = 0.0f;
  float slack_s = 0.0f;
  bool is_endpoint = false;
  bool is_output_pin = false;
  EndpointGroup ep_group = EndpointGroup::kReg2Reg;
};

struct ExplicitConeEdgeInput {
  ieco::PinId from_pin = ieco::kInvalidId;
  ieco::PinId to_pin = ieco::kInvalidId;
  float delay_s = 0.0f;
  bool is_wire = false;
};

class CriticalConeGraph;

/// Lightweight incremental virtual arrival/required propagator over CriticalConeGraph.
/// Updated as edits are packed into a wave to prevent disjoint edits on the same path
/// from jointly overshooting target slack.
class VirtualSlackGraph {
 public:
  explicit VirtualSlackGraph(const CriticalConeGraph& cone);

  float estimatedSlack(uint32_t pin_idx) const;
  float pinEstimatedSlack(ieco::PinId pin, float fallback_slack) const;
  float instEstimatedSlack(ieco::InstId inst, float fallback_slack) const;

  /// Apply an additive delay change at `pin_idx` (delta_s < 0 => speedup, > 0 => slowdown)
  /// and propagate forward arrivals + backward requireds in levelized order.
  void applyPinDelayDelta(uint32_t pin_idx, float delta_s);
  void applyInstDelayDelta(ieco::InstId inst, float delta_s);

 private:
  const CriticalConeGraph* cone_ = nullptr;
  std::vector<float> arrival_delta_;
  std::vector<float> required_delta_;
  std::vector<float> node_delta_;
  std::vector<uint8_t> at_in_q_;
  std::vector<uint8_t> rt_in_q_;
  std::vector<std::vector<uint32_t>> at_buckets_;
  std::vector<std::vector<uint32_t>> rt_buckets_;
};

/// Pin-level timing-arc critical cone DAG with Kirchoff-conserved endpoint/startpoint
/// flows and multi-clock-domain-safe dual weights W_g.
class CriticalConeGraph {
 public:
  static constexpr uint32_t kInvalidIdx = std::numeric_limits<uint32_t>::max();

  /// Build exact timing-arc critical cone directly from DesignView + TimingView.
  static CriticalConeGraph build(const ieco::DesignView& design,
                                 const ieco::TimingView& timing,
                                 const TechDesignScale& scale,
                                 const CriticalConeOptions& opts = {});

  /// Build directly from explicit pin nodes & directed timing-arc edges (for tests / replay).
  static CriticalConeGraph buildFromExplicitDag(
      const std::vector<ExplicitConePinInput>& pin_inputs,
      const std::vector<ExplicitConeEdgeInput>& edge_inputs,
      float d_fo4_s, const CriticalConeOptions& opts = {});

  VirtualSlackGraph makeVirtualSlackGraph() const { return VirtualSlackGraph(*this); }

  bool empty() const { return nodes_.empty(); }
  uint32_t numPins() const { return static_cast<uint32_t>(nodes_.size()); }
  int32_t maxTopoLevel() const { return max_topo_level_; }
  bool truncated() const { return truncated_; }
  uint32_t droppedCycleEdges() const { return dropped_cycle_edges_; }

  uint32_t pinIndex(ieco::PinId pin) const {
    auto it = pin_to_idx_.find(pin);
    return (it != pin_to_idx_.end()) ? it->second : kInvalidIdx;
  }
  const ConeInstInfo* instInfo(ieco::InstId inst) const {
    auto it = inst_to_idx_.find(inst);
    return (it != inst_to_idx_.end()) ? &insts_[it->second] : nullptr;
  }

  // Apply the bottleneck boost once when ordering candidates. Keep the
  // original ROI for within-cell choice, cost thresholds and acceptance.
  double flowRank(ieco::InstId inst, double roi) const {
    const auto* info = instInfo(inst);
    return info ? roi * info->hourglass_boost : roi;
  }

  float activeWns() const { return active_wns_s_; }
  float negWns() const { return neg_wns_s_; }
  float reg2regWns() const { return reg2reg_wns_s_; }
  float rawReg2RegWns() const { return raw_reg2reg_wns_s_; }
  float rawReg2IcgWns() const { return raw_reg2icg_wns_s_; }
  float rawReg2OutWns() const { return raw_reg2out_wns_s_; }
  bool hasPosReg2RegUnderNegGlobal() const {
    return has_neg_violations_ && std::isfinite(raw_reg2reg_wns_s_) && raw_reg2reg_wns_s_ >= 0.0f;
  }
  double negTns() const { return neg_tns_s_; }
  double totalEpMass() const { return total_ep_mass_; }
  bool hasNegViolations() const { return has_neg_violations_; }
  bool hasNegReg2Reg() const { return has_neg_reg2reg_; }
  float targetSlack() const { return target_slack_s_; }

  float domainGroupWns(uint32_t clock_domain, EndpointGroup grp) const {
    const uint64_t key = (static_cast<uint64_t>(clock_domain) << 2) | static_cast<uint64_t>(grp);
    if (auto it = domain_group_wns_s_.find(key); it != domain_group_wns_s_.end()) {
      return it->second;
    }
    if (auto dit = domain_wns_s_.find(clock_domain); dit != domain_wns_s_.end()) {
      return dit->second;
    }
    return active_wns_s_;
  }
  EndpointGroup pinEndpointGroup(ieco::PinId pin) const {
    const uint32_t idx = pinIndex(pin);
    return (idx != kInvalidIdx) ? nodes_[idx].ep_group : EndpointGroup::kReg2Reg;
  }

  const std::vector<ConePinNode>& nodes() const { return nodes_; }
  const std::vector<ConeArcEdge>& edges() const { return edges_; }
  const std::vector<std::vector<uint32_t>>& fwdEdges() const { return fwd_edges_; }
  const std::vector<std::vector<uint32_t>>& revEdges() const { return rev_edges_; }
  const std::vector<uint32_t>& topoOrder() const { return topo_order_; }
  const std::vector<ConeInstInfo>& insts() const { return insts_; }
  const std::vector<std::pair<ieco::PinId, float>>& activeEndpoints() const {
    return active_endpoints_;
  }
  const std::unordered_map<uint32_t, float>& domainWns() const { return domain_wns_s_; }

 private:
  void finalizeDagAndFlows(float d_fo4_s, const CriticalConeOptions& opts);

  float active_wns_s_ = std::numeric_limits<float>::infinity();
  float neg_wns_s_ = 0.0f;
  float reg2reg_wns_s_ = std::numeric_limits<float>::infinity();
  float raw_reg2reg_wns_s_ = std::numeric_limits<float>::infinity();
  float raw_reg2icg_wns_s_ = std::numeric_limits<float>::infinity();
  float raw_reg2out_wns_s_ = std::numeric_limits<float>::infinity();
  double neg_tns_s_ = 0.0;
  double total_ep_mass_ = 1.0;
  bool has_neg_violations_ = false;
  bool has_neg_reg2reg_ = false;
  float target_slack_s_ = 0.0f;
  int32_t max_topo_level_ = 0;
  bool truncated_ = false;
  uint32_t dropped_cycle_edges_ = 0;

  std::vector<ConePinNode> nodes_;
  std::vector<ConeArcEdge> edges_;
  std::vector<std::vector<uint32_t>> fwd_edges_;
  std::vector<std::vector<uint32_t>> rev_edges_;
  std::vector<uint32_t> topo_order_;
  std::vector<ConeInstInfo> insts_;
  std::vector<std::pair<ieco::PinId, float>> active_endpoints_;
  std::unordered_map<uint32_t, float> domain_wns_s_;
  std::unordered_map<uint64_t, float> domain_group_wns_s_;
  std::unordered_map<ieco::PinId, uint32_t> pin_to_idx_;
  std::unordered_map<ieco::InstId, uint32_t> inst_to_idx_;
};

}  // namespace ecc_placeopt::analysis
