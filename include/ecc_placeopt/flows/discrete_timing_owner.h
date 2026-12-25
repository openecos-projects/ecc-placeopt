#pragma once

/// @file discrete_timing_owner.h
/// @brief flows/discrete_timing_owner.py DiscreteTimingOwner (lut_action
/// sizing: run_sizing, restore_sizing_state, sync_native_sizing,
/// publish_geometry), with discrete_sizing_state.SizingState,
/// discrete_gradient_topk/oscillation.CellOscillationState,
/// discrete_timing_diagnostics and routability/cooptimization_area.
/// Buffering, trial diagnostics and the surrogate (off) action mode are
/// rejected.

#include <ecc_placeopt/flows/discrete/sizing_filter.h>
#include <ecc_placeopt/ops/discrete_gradient_topk/action_tables.h>
#include <ecc_placeopt/ops/discrete_gradient_topk/runtime_cells.h>
#include <ecc_placeopt/ops/timing_propagation/discrete_actions.h>
#include <ecc_placeopt/place_obj.h>

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <vector>

namespace ecc_placeopt::flows {

struct DiscreteTimingMetricsSnapshot {
  bool valid = false;
  double wns = 0.0;
  double tns = 0.0;
};

/// CellOscillationState
struct CellOscillationState {
  struct Snapshot {
    std::optional<std::string> phase;
    std::map<int64_t, std::vector<int64_t>> history;
    std::map<int64_t, int64_t> frozen_until;
    int64_t reversals = 0, repeated_reversals = 0;
  };
  int64_t cooldown_rounds = 2;
  Snapshot state;

  torch::Tensor blocked(const std::string& phase, int64_t iteration, int64_t count);
  void record(const std::string& phase, int64_t iteration, const std::vector<int64_t>& instance_ids,
              const std::vector<int64_t>& previous_ids, const std::vector<int64_t>& target_ids);

 private:
  void begin_phase(const std::string& phase);
};

/// AreaState (cooptimization_area.py)
struct AreaState {
  double movable = 0, filler = 0, capacity = 0;
  double density() const { return (movable + filler) / capacity; }
  bool fits() const { return movable <= capacity; }
};

/// capture_area(data, placedb, virtual_area, capacity)
AreaState capture_area(const PlaceDataCollection& data, const MacroPlaceDB& placedb, double virtual_area = 0.0,
                       std::optional<double> capacity = std::nullopt);

/// Consume a sizing window's net area change from existing placement fillers,
/// preserving their centers and respecting the placement capacity.
double rescale_filler_nodes(const AreaState& before, double after_movable,
                            GeometryTensors& geometry, const torch::Tensor& pos,
                            int64_t num_filler_nodes);

/// Shared per-window 25% remaining-area budget across S5 and B1 (flows/discrete/common.py).
struct S5B1WindowAreaBudget {
  static constexpr double kDefaultMaxDensityRatio = 0.90;
  static constexpr double kDefaultWindowRemainingFraction = 0.25;
  static constexpr double kFitsFloatTolerance = 1.0e-2;

  bool enabled = false;
  double entry_movable = 0.0;
  double placement_capacity = 0.0;
  double max_density_ratio = kDefaultMaxDensityRatio;
  double max_remaining_fraction = kDefaultWindowRemainingFraction;
  double safe_ceiling = 0.0;
  double remaining_area = 0.0;
  double max_window_area_delta = 0.0;
  double window_capacity = 0.0;
  double fits_capacity = 0.0;
  std::optional<double> median_buffer_area;
  int64_t window_buffer_equivalent_count = 0;
  std::optional<double> proposal_buffer_area;

  static S5B1WindowAreaBudget for_window(
      const AreaState& entry,
      std::optional<double> median_buffer_area = std::nullopt,
      std::optional<double> proposal_buffer_area = std::nullopt,
      double max_density_ratio = kDefaultMaxDensityRatio,
      double max_remaining_fraction = kDefaultWindowRemainingFraction);

  double remaining_window_allowance(double current_movable) const;
  double round_allowance(double current_movable, int64_t round_idx, int64_t total_rounds) const;
  double round_capacity(double current_movable, int64_t round_idx, int64_t total_rounds) const;
  double sizing_budget_percent(double current_movable, int64_t sizeable_count, double fallback_percent) const;
  std::optional<double> buffering_selection_fraction(
      double current_movable, int64_t affected_net_count, double fallback_fraction,
      std::optional<int64_t> round_idx = std::nullopt,
      std::optional<int64_t> total_rounds = std::nullopt) const;
  Params::Json to_summary(double after_sizing_movable, double after_window_movable) const;
};

/// Resolve (median_buffer_area, proposal_buffer_area) in padded PlaceDB units.
std::pair<std::optional<double>, std::optional<double>> resolve_buffer_area_estimates(
    const PlaceDataCollection& data, const MacroPlaceDB& placedb, const PlaceOptConfig& cfg);

struct PinGeometrySnapshot {
  torch::Tensor pin_offset_x;
  torch::Tensor pin_offset_y;
  torch::Tensor original_pin_offset_x;
  torch::Tensor original_pin_offset_y;
};

/// SizingState
struct SizingState {
  torch::Tensor size, vt, masters;
  CellOscillationState::Snapshot oscillation;
  PinGeometrySnapshot pin_geometry;

  static SizingState capture(const PlaceDataCollection& data, const CellOscillationState& oscillation);
  torch::Tensor restore_parameters(PlaceDataCollection& data) const;
  bool restore_pin_geometry(PlaceDataCollection& data) const;
};

/// objective_snapshot(model, loss) / phase_metrics(snapshot)
Params::Json objective_snapshot(const PlaceObj& model, const ops::TimingPropagation* timing, const torch::Tensor& loss,
                                const Params::Json& timing_metrics);
Params::Json phase_metrics(const Params::Json& snapshot);

/// timing_electrical_window: the timing lane discrete sizing uses, restored
/// (with the size/VT requires_grad flags) on destruction.
struct ElectricalWindow {
  ElectricalWindow(PlaceOptConfig& cfg, PlaceDataCollection& data);
  ~ElectricalWindow();
  PlaceOptConfig& cfg;
  PlaceDataCollection& data;
  PlacementSizingMode mode;
  TimingObjectiveLane lane;
  bool timing_objective;
  torch::Tensor size, vt;
  bool size_requires_grad, vt_requires_grad;
};

/// DIFF_SIZING_ACTION_MASKS / timing_sizing_action_mask
std::array<bool, 4> diff_sizing_action_mask(const std::string& action);

class DiscreteTimingOwner {
 public:
  DiscreteTimingOwner(PlaceOptConfig& cfg, MacroPlaceDB& placedb, PlaceDataCollection& data, PlaceOpCollection& ops);

  /// run_sizing(model, pos, geometry, capacity, action_mask)
  Params::Json run_sizing(PlaceObj& model, const torch::Tensor& pos, ops::SizingWindowGeometry& geometry, double capacity,
                          const std::optional<std::array<bool, 4>>& action_mask);
  /// sync_native_sizing: commit changed masters to the ECC database.
  Params::Json sync_native_sizing();
  /// publish_geometry(model): publish_area and refresh_after_geometry_change.
  AreaState publish_geometry(PlaceObj& model);

  CellOscillationState& oscillation() { return oscillation_; }
  const CellOscillationState& oscillation() const { return oscillation_; }
  torch::Tensor& native_cell_ids() { return native_cell_ids_; }
  const torch::Tensor& native_cell_ids() const { return native_cell_ids_; }
  const PlaceOptConfig& cfg() const { return cfg_; }
  PlaceOptConfig& cfg() { return cfg_; }
  MacroPlaceDB& placedb() { return placedb_; }
  const MacroPlaceDB& placedb() const { return placedb_; }
  PlaceDataCollection& data() { return data_; }
  const PlaceDataCollection& data() const { return data_; }
  PlaceOpCollection& ops() { return ops_; }
  const PlaceOpCollection& ops() const { return ops_; }
  IncrementalSizingCache& incremental_sizing_cache() { return incremental_sizing_cache_; }

  double capacity = 0;
  int64_t round_index = 0;
  const S5B1WindowAreaBudget* active_area_budget = nullptr;

  double effective_fits_capacity(double cap) const {
    if (active_area_budget && active_area_budget->enabled && cap == active_area_budget->window_capacity) {
      return active_area_budget->fits_capacity;
    }
    return cap;
  }

 private:
  torch::Tensor loss(PlaceObj& model, const torch::Tensor& pos, ops::DiscreteActionContext* context);
  std::pair<torch::Tensor, std::shared_ptr<ops::DiscreteActionContext>> action_loss(PlaceObj& model, const torch::Tensor& pos);
  Params::Json sync(PlaceObj& model, const std::vector<int64_t>& inst_ids, const std::vector<int64_t>& cell_ids,
                    const std::vector<int64_t>& vts, const std::vector<double>& sizes, ops::SizingWindowGeometry& geometry);
  void restore_sizing_state(PlaceObj& model, const SizingState& best, ops::SizingWindowGeometry& geometry);
  bool fits(double capacity) const;

  PlaceOptConfig& cfg_;
  MacroPlaceDB& placedb_;
  PlaceDataCollection& data_;
  PlaceOpCollection& ops_;
  CellOscillationState oscillation_;
  ops::QuadCandidateTable candidates_;
  ops::DiscreteActionCache action_context_cache_;
  ops::RuntimeArcCache arc_cache_;
  IncrementalSizingCache incremental_sizing_cache_;
  torch::Tensor native_cell_ids_;
  DiscreteTimingMetricsSnapshot last_timing_metrics_;
  std::shared_ptr<ops::DiscreteActionContext> last_context_;
  torch::Tensor tns_score_loss_, wns_score_loss_, score_loss_;
};

/// Derive restore-verification relative tolerance from active incremental STA early-stop config.
/// Keeps exact-mode checks (nullptr or all-zero relative tolerances) strictly at 1e-5 while
/// remaining consistent with non-zero EarlyStopConfig tolerances (e.g. 1e-4 slew early-stop).
double sizing_restore_relative_tolerance(
    const dreamplace::IncrementalSizingEngine::EarlyStopConfig* early_stop);

}  // namespace ecc_placeopt::flows
