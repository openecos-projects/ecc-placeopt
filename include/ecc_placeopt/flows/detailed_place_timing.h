#pragma once

/// @file detailed_place_timing.h
/// @brief Port of dreamplace/flows/post_gp/detailed_place_timing.py and
/// dreamplace/flows/post_gp/detailed_place_star_tdp.py: timing-driven net
/// weighting, 1st+2nd-order StarTdp pair guidance, CTS clock-tree locking,
/// and sequential/critical displacement bounds for ABCDPlace detailed placement.

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/ops/detailed_place/detailed_place_op.h>

#include <torch/torch.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace ecc_placeopt {

class MacroPlaceDB;
class NonLinearPlace;
class PlaceObj;
struct PlaceDataCollection;
struct PlaceOpCollection;

namespace flows {

struct DetailedPlaceGuidanceSummary {
  std::string status = "disabled";
  std::string mode = "star_tdp";
  std::string error;
  int64_t num_nets = 0;
  int64_t num_negative_nets = 0;
  int64_t num_weighted_nets = 0;
  int64_t num_star_pairs = 0;
  double max_star_pair_a = 0.0;
  double max_star_pair_b = 0.0;
  double wns = 0.0;
  double tns = 0.0;
  double sens_ref = 0.0;
  double max_weight_actual = 1.0;
  double mean_weight = 1.0;
  int64_t num_disp_limited_nodes = 0;
  int64_t num_clock_locked_nodes = 0;
  int64_t num_sequential_limited_nodes = 0;
  double critical_max_disp_rows = -1.0;
  double sequential_max_disp_rows = 14.0;
  double elapsed_ms = 0.0;
};

struct StarTdpAdjointOutputs {
  double wns = 0.0;
  double tns = 0.0;
  torch::Tensor grad_delay_pin;
  torch::Tensor grad_delay_cap_pin;
  torch::Tensor grad_load_pin;
  torch::Tensor pin_slack;
  double r_unit = 1.0;
  double c_unit = 1.0;
  double coordinate_to_um = 1.0;
  double clock_period_ps = 0.0;
  double tau_ps = 10.0;
  double slack_margin_ps = 200.0;
  bool egr_calibrated = false;
  double egr_c_scale = 1.0;
};

/// Adaptive softmax temperature for DP StarTimingAdjoint: clamp(0.10 * |WNS|, 10, 80) ps.
double compute_dp_adaptive_tau_ps(double wns_ps);

/// Continuous positive slack margin for DP near-critical protection: max(200 ps, 0.10 * T_clk).
double compute_dp_slack_margin_ps(double clock_period_ps);

/// Thread-local telemetry from the latest DP timing evaluation (for DP guard & crit-hop).
std::optional<std::pair<double, double>> last_detailed_place_eval_wns_tns();
torch::Tensor last_detailed_place_eval_pin_slack();
double last_detailed_place_eval_clock_period_ps();

using DetailedPlaceGuidanceFn =
    std::function<std::optional<ops::DetailedPlaceGuidance>(const torch::Tensor& pos, const std::string& stage_label)>;

/// Map per-pin timing slacks to per-net detailed-placement weights.
std::pair<torch::Tensor, DetailedPlaceGuidanceSummary> compute_detailed_place_net_weights(
    const torch::Tensor& pin_slack,
    const torch::Tensor& flat_net2pin_map,
    const torch::Tensor& flat_net2pin_start_map,
    std::optional<double> wns = std::nullopt,
    double max_weight = 4.0,
    double exponent = 2.0,
    double slack_margin_ratio = 0.05,
    std::optional<int64_t> ignore_net_degree = std::nullopt,
    const std::vector<int32_t>* clock_net_ids = nullptr,
    bool zero_clock_net_weight = false,
    torch::ScalarType dtype = torch::kFloat32,
    torch::Device device = torch::kCPU,
    double slack_margin_ps = 200.0);

/// Identify movable CTS clock-tree cells (buffers/inverters/ICGs) driving clock nets.
std::vector<int64_t> find_movable_clock_tree_nodes(
    const std::vector<int32_t>& clock_net_ids,
    const torch::Tensor& net2driver_pin_map,
    const torch::Tensor& pin2node_map,
    const torch::Tensor& flat_node2pin_map,
    const torch::Tensor& flat_node2pin_start_map,
    const torch::Tensor& pin2net_map,
    int64_t num_movable_nodes);

/// Identify movable sequential clock-sink cells (registers/latches), excluding locked CTS nodes.
std::vector<int64_t> find_movable_clock_sink_nodes(
    const std::vector<int32_t>& clock_net_ids,
    const torch::Tensor& flat_node2pin_map,
    const torch::Tensor& flat_node2pin_start_map,
    const torch::Tensor& pin2net_map,
    int64_t num_movable_nodes,
    const std::vector<int64_t>* excluded_node_ids = nullptr);

/// Build per-node Manhattan displacement limits by timing/clock role:
/// `< 0` unlimited, `> 0` bounded in placement units, `0` locked.
std::pair<torch::Tensor, int64_t> compute_detailed_place_node_max_disp(
    const torch::Tensor& net_weights,
    const torch::Tensor& flat_node2pin_map,
    const torch::Tensor& flat_node2pin_start_map,
    const torch::Tensor& pin2net_map,
    int64_t num_movable_nodes,
    double row_height,
    double critical_max_disp_rows = -1.0,
    const std::vector<int64_t>* sequential_node_ids = nullptr,
    double sequential_max_disp_rows = -1.0,
    const std::vector<int64_t>* locked_node_ids = nullptr,
    torch::ScalarType dtype = torch::kFloat32,
    torch::Device device = torch::kCPU);

/// Build StarTdp net weights and optional 1st+2nd-order StarPairCSR for DP.
std::tuple<torch::Tensor, std::optional<ops::StarPairCSR>, DetailedPlaceGuidanceSummary>
compute_detailed_place_star_tdp_guidance(
    const torch::Tensor& grad_delay_pin,
    const torch::Tensor& grad_load_pin,
    const torch::Tensor& flat_net2pin_map,
    const torch::Tensor& flat_net2pin_start_map,
    const torch::Tensor& net2driver_pin_map = {},
    const torch::Tensor& pin2node_map = {},
    int64_t num_movable_nodes = 0,
    const torch::Tensor& pin_caps = {},
    const torch::Tensor& grad_delay_cap_pin = {},
    double r_unit = 1.0,
    double c_unit = 1.0,
    double coordinate_to_um = 1.0,
    double row_height = 1.0,
    std::optional<double> wns = std::nullopt,
    double max_weight = 4.0,
    double quantile = 0.95,
    std::optional<int64_t> ignore_net_degree = std::nullopt,
    const std::vector<int32_t>* clock_net_ids = nullptr,
    bool zero_clock_net_weight = false,
    torch::ScalarType dtype = torch::kFloat32,
    torch::Device device = torch::kCPU,
    double slack_margin_ps = 200.0);

/// Net-only StarTdp weights wrapper.
std::pair<torch::Tensor, DetailedPlaceGuidanceSummary> compute_detailed_place_star_tdp_net_weights(
    const torch::Tensor& grad_delay_pin,
    const torch::Tensor& grad_load_pin,
    const torch::Tensor& flat_net2pin_map,
    const torch::Tensor& flat_net2pin_start_map,
    const torch::Tensor& pin_caps = {},
    double r_unit = 1.0,
    double c_unit = 1.0,
    std::optional<double> wns = std::nullopt,
    double max_weight = 4.0,
    double quantile = 0.95,
    std::optional<int64_t> ignore_net_degree = std::nullopt,
    const std::vector<int32_t>* clock_net_ids = nullptr,
    bool zero_clock_net_weight = false,
    torch::ScalarType dtype = torch::kFloat32,
    torch::Device device = torch::kCPU,
    double slack_margin_ps = 200.0);

/// Epoch-safe composite cache key for DP ExactEgr-to-Steiner scale reuse during
/// lightweight `[DP-CRIT-HOP]` candidate wave checks.
struct DpExactEgrCacheKey {
  const MacroPlaceDB* db = nullptr;
  int64_t topology_generation = 0;
  int64_t num_pins = 0;
  int64_t num_nets = 0;
  uint64_t sizing_sig = 0;
  uint64_t rc_model_sig = 0;
  uint64_t route_epoch = 0;

  bool operator==(const DpExactEgrCacheKey& o) const {
    return db == o.db && topology_generation == o.topology_generation &&
           num_pins == o.num_pins && num_nets == o.num_nets &&
           sizing_sig == o.sizing_sig && rc_model_sig == o.rc_model_sig &&
           route_epoch == o.route_epoch;
  }
};

/// Bump the DP ExactEgr route/RC invalidation epoch and clear cached scale tensors
/// (call after accepted structural/placement edits or RC/route model refreshes).
void invalidate_dp_exact_egr_cache();
uint64_t current_dp_exact_egr_route_epoch();

/// Pure compatibility predicate validating topology, sizing, RC model, route epoch,
/// and placement geometry drift before reusing cached DP ExactEgr scale ratios.
bool is_dp_exact_egr_cache_compatible(
    const DpExactEgrCacheKey& cached_key,
    const DpExactEgrCacheKey& live_key,
    const torch::Tensor& cached_pos_cpu,
    const torch::Tensor& live_pos,
    int64_t num_movable,
    double row_height,
    double max_mean_disp_rows = 2.0,
    double max_moved_frac = 0.10);

/// Run one lightweight 3D-ExactEgr-calibrated Steiner-RC + TimingPropagation VJP pass for StarTdp DP.
StarTdpAdjointOutputs evaluate_star_tdp_adjoints(
    PlaceObj& model,
    const PlaceOptConfig& cfg,
    const MacroPlaceDB& placedb,
    PlaceDataCollection& data,
    PlaceOpCollection& ops,
    const torch::Tensor& pos,
    const std::string& stage_label = "pre_dp");

/// Run a lightweight STA pass on `pos` and build timing guidance for DP.
std::pair<std::optional<ops::DetailedPlaceGuidance>, DetailedPlaceGuidanceSummary>
evaluate_detailed_place_guidance(
    PlaceObj* model,
    const PlaceOptConfig& cfg,
    const MacroPlaceDB& placedb,
    PlaceDataCollection& data,
    PlaceOpCollection& ops,
    const torch::Tensor& pos,
    const std::string& stage_label = "pre_dp",
    const std::function<void(const torch::Tensor&)>& refresh_topology_fn = {});

/// Build the lazy STA guidance callback passed to `run_detailed_placement`.
DetailedPlaceGuidanceFn build_detailed_place_guidance_fn(
    NonLinearPlace& placer,
    const PlaceOptConfig& cfg,
    const MacroPlaceDB& placedb,
    PlaceObj* model = nullptr);

}  // namespace flows
}  // namespace ecc_placeopt
