// SPDX-License-Identifier: Apache-2.0
// Lillis-Cheng-Lin Dual-Polarity (BUF + INV) Van Ginneken Pareto-frontier DP
// + multi-net CUDA/CPU Van Ginneken forest solver backed natively by iECO.
#pragma once

#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/opt/buffering/buffered_net.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ieco/design_view.hpp"
#include "ieco/eco_transaction.hpp"
#include "ieco/routing_view.hpp"
#include "ieco/timing_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::opt {

struct DualPolarityLoad {
  ieco::PinId pin = ieco::kInvalidId;
  int32_t x = 0;
  int32_t y = 0;
  float capacitance_f = 0.0f;
  float required_rise_s = 0.0f;
  float required_fall_s = 0.0f;
  float buffered_slew_bonus_s = 0.0f;
  float buffered_slew_bonus_rise_s = -1.0f;  // < 0 => use buffered_slew_bonus_s
  float buffered_slew_bonus_fall_s = -1.0f;  // < 0 => use buffered_slew_bonus_s
  bool inverted = false;
  uint32_t serial_room = std::numeric_limits<uint32_t>::max();
};

struct DualPolarityRepeater {
  ieco::MasterId master = ieco::kInvalidId;
  float input_cap_f = 0.0f;
  float intrinsic_rise_s = 0.0f;
  float intrinsic_fall_s = 0.0f;
  float drive_res_rise_ohm = 0.0f;
  float drive_res_fall_ohm = 0.0f;
  float max_cap_f = std::numeric_limits<float>::infinity();
  double area_um2 = 0.0;
  bool is_inverter = false;
};

struct DualPolarityDriverCandidate {
  ieco::MasterId master = ieco::kInvalidId;
  float intrinsic_rise_s = 0.0f;
  float intrinsic_fall_s = 0.0f;
  float drive_res_rise_ohm = 0.0f;
  float drive_res_fall_ohm = 0.0f;
  float max_cap_f = std::numeric_limits<float>::infinity();
  float upstream_delay_penalty_s = 0.0f;
  double area_um2 = 0.0;
};

struct VgTreeConstraints {
  bool preserve_frontier = false;
  bool parallel_split = false;
  bool include_downsize_drivers = false;
  bool enable_multi_topology = false;
  bool enable_area_aware_selection = false;
  bool enable_dp_physical_guards = false;
  // Remaining repeater slots on each path after existing cells are counted.
  std::function<uint32_t(ieco::PinId)> serial_room;
};

struct DualPolarityVgInput {
  ieco::NetId root_net = ieco::kInvalidId;
  ieco::InstId driver_inst = ieco::kInvalidId;
  int32_t root_x = 0;
  int32_t root_y = 0;
  float driver_intrinsic_s = 0.0f;
  float driver_res_ohm = 0.0f;
  float driver_max_cap_f = std::numeric_limits<float>::infinity();
  std::vector<DualPolarityDriverCandidate> driver_candidates;
  float slew_limit_s = std::numeric_limits<float>::infinity();
  float ref_fo4_delay_s = 0.0f;
  float ref_input_cap_f = 0.0f;
  float stage_cost_s = -1.0f;  // < 0 => 0.042 * ref_fo4_delay_s
  double wire_res_per_m = 0.0;
  double wire_cap_per_m = 0.0;
  int32_t dbu_per_micron = 1000;
  uint32_t max_buffers = 10;
  uint32_t max_depth = 4;
  uint32_t max_fanout = 20;
  uint32_t max_frontier = 48;
  int32_t max_wire_step_dbu = 0;  // <= 0 => auto Bakoglu 0.18 * L_opt
  std::function<bool(int32_t x, int32_t y, int32_t& out_x, int32_t& out_y)>
      resolve_buffer_site;
  std::vector<DualPolarityLoad> loads;
  std::vector<DualPolarityRepeater> repeaters;

  // Optional absolute slack at the root, including paths that leave the
  // driver on another output. Called before selecting a frontier entry.
  using RootSlack = std::function<double(const DualPolarityDriverCandidate&,
                                         double cap_f, double req_rise_s, double req_fall_s)>;
  RootSlack root_slack;
  // Optional 1-hop downstream slew-recovery bonus for a critical direct (unbuffered)
  // sink when off-path loads are isolated and root cap drops below the live net cap.
  using DirectSlewBonus = std::function<double(const DualPolarityDriverCandidate&,
                                               double cap_f, bool has_direct_load)>;
  DirectSlewBonus direct_slew_bonus;
  bool preserve_frontier = false;
  bool parallel_split = false;
  bool enable_area_aware_selection = false;
  bool enable_multi_topology = false;
  bool enable_dp_physical_guards = false;
};

struct DualPolarityVgResult {
  bool valid = false;
  ieco::BufferTreePlan plan;
  ieco::MasterId chosen_driver_master = ieco::kInvalidId;
  double root_slack_s = -std::numeric_limits<double>::infinity();
  double root_cap_f = 0.0;
  uint32_t repeater_count = 0;
};

struct VgForestOptions {
  bool prefer_cuda = true;
  bool use_gr_routes = true;
  uint32_t max_repeaters_in_lib = 6;
  size_t max_cuda_memory_bytes = size_t{512} * 1024 * 1024;
};

struct VgForestSolutions {
  std::vector<ieco::BufferTreePlan> plans;
  uint32_t nets_collected = 0;
  std::string backend_used = "cpu";
  std::string cuda_fallback;
};

/// Build DualPolarityRepeater library entries directly from iECO + CellCandidates.
std::vector<DualPolarityRepeater> buildDualPolarityRepeaters(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    const CellCandidates& candidates, const analysis::TechDesignScale& scale,
    bool include_inverters = true, uint32_t max_repeaters = 10);

/// Lillis-Cheng-Lin Dual-Polarity (BUF + INV) Van Ginneken DP over a single net.
/// Supports joint (driver_master, repeater_tree) optimization and spatial site
/// feasibility gating.
DualPolarityVgResult solveDualPolarityVg(const DualPolarityVgInput& input,
                                         const BufferedNetPtr& base_tree = nullptr);

/// Convenience wrapper building DualPolarityVgInput from a live iECO net.
DualPolarityVgResult solveDualPolarityVgForNet(
    ieco::NetId net, const ieco::DesignView& design, const ieco::TimingView& timing,
    const analysis::ParasiticEstimator& parasitics,
    const analysis::TechDesignScale& scale, const CellCandidates& candidates,
    const ieco::RoutingView* routing = nullptr,
    std::function<bool(int32_t, int32_t, int32_t&, int32_t&)> resolve_site = {},
    bool include_inverters = true, bool include_driver_candidates = true,
    bool use_gr_routes = true, bool single_buffer_only = false,
    std::span<const ieco::PinId> coupled_outputs = {}, bool* scored_internal_arcs = nullptr,
    uint32_t max_depth = 4, const VgTreeConstraints& constraints = {});

/// Batch forest solver using vgCudaSolve (--fmad=false) when CUDA is available
/// (falling back automatically to IEEE-754 bit-equivalent vgCpuSolve).
VgForestSolutions solveVgForest(
    std::span<const ieco::NetId> nets, const ieco::DesignView& design,
    const ieco::TimingView& timing, const analysis::ParasiticEstimator& parasitics,
    const analysis::TechDesignScale& scale, const CellCandidates& candidates,
    const ieco::RoutingView* routing = nullptr, const VgForestOptions& opts = {});

}  // namespace ecc_placeopt::opt
