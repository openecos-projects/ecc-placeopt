// Hold flows: flows/hold_objective.py and flows/hold_rc.py.
//
// hold_objective.py: coefficients/margin and current-evaluation deficit loss.

#include <ecc_placeopt/flows/hold_timing.h>
#include <ecc_placeopt/ops/placeio_ecc/timing_schema.h>
#include <ecc_placeopt/ops/rc_timing/rc_timing.h>
#include <ecc_placeopt/ops/timing_propagation/early_propagation.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/place_obj.h>

#include <cmath>
#include <vector>

namespace ecc_placeopt::flows {

std::optional<HoldObjective> HoldObjective::from_config(const PlaceOptConfig& cfg) {
  HoldObjective result{cfg.timing.timing_hold_coefficients.wns,
                       cfg.timing.timing_hold_coefficients.tns,
                       1000.0 * cfg.timing.timing_hold_margin_ns};
  for (double value : {result.wns, result.tns, result.margin_ps}) {
    TORCH_CHECK(std::isfinite(value) && value >= 0, "hold coefficients and margin must be finite and nonnegative");
  }
  const bool enabled = cfg.timing.timing_hold_enabled;
  TORCH_CHECK(!result.active() || enabled, "nonzero hold coefficients require timing_hold_enabled");
  if (!enabled) return std::nullopt;
  TORCH_CHECK(cfg.timing.with_sta, "timing_hold_enabled requires STA");
  TORCH_CHECK(!result.active() || cfg.discrete.placement_sizing_mode == PlacementSizingMode::SizeOnly ||
              cfg.timing.timing_placement_carrier == TimingCarrierMode::DirectLoss,
              "joint setup/hold placement currently requires direct_loss");
  return result;
}

torch::Tensor HoldObjective::loss(const std::optional<ops::TimingEvaluation>& evaluation) const {
  TORCH_CHECK(evaluation && evaluation->hold, "joint hold loss requires the current complete timing evaluation");
  if (!active()) return torch::zeros({}, evaluation->hold->hold_wns.options().requires_grad(false));
  auto deficit = evaluation->hold->deficits(margin_ps);
  auto weighted_wns = wns * deficit[0];
  auto weighted_tns = tns * deficit[1];
  return weighted_wns + weighted_tns;
}


// hold_rc.py: independent min Liberty pin caps, SDC min output loads and live
// RC on the current tree. Sizing/actions/GR remain at their unmigrated owners.

HoldRC::HoldRC(const ops::HoldTimingData& data) : tables_(data.min_pin_caps), output_caps_(data.output_caps) {}

std::array<torch::Tensor, 3> HoldRC::pin_caps(PlaceObj& model, const torch::Tensor& base) const {
  const auto& data = model.data_collections_;
  std::array<torch::Tensor, 3> result{base, torch::zeros_like(base), torch::zeros_like(base)};
  const bool use_sizing_limits = model.sizing_limit_cache_
      && model.active_timing_surrogate_mode_ != "lut_only"
      && data.get_size_var().defined() && data.get_vt_var().defined()
      && model.inst_pins_mask.defined();
  if (use_sizing_limits) {
    std::vector<torch::Tensor> tables;
    tables.reserve(2);
    for (const auto& table : tables_) tables.push_back(table.to(base.options()));
    auto sized = model.sizing_limit_cache_->compute(
        tables, data.get_size_var(), data.get_vt_var(), model.inst_pins_mask);
    TORCH_CHECK(sized.size() == 2, "sizing-limit cache returned an invalid hold-cap property count");
    result[1] = std::move(sized[0]);
    result[2] = std::move(sized[1]);
  } else {
    auto [mask, ids] = PlaceObj::pin_2_libpin_ids(data.sizing.inst_libcell_offset, data);
    mask = mask.to(base.device()); ids = ids.to(base.device());
    for (int edge = 0; edge < 2; ++edge) {
      auto table = tables_[edge].to(base.options());
      result[edge+1].index_put_({mask}, table.index({ids}));
    }
  }
  for (int edge = 0; edge < 2; ++edge) {
    auto endpoints = data.timing.end_points.to(base.device());
    result[edge+1].index_put_({endpoints}, result[edge+1].index({endpoints}) + output_caps_[edge].to(result[edge+1].options()));
  }
  return result;
}

EarlyRCInputs HoldRC::evaluate(PlaceObj& model, const torch::Tensor& x, const torch::Tensor& y, const torch::Tensor& base) const {
  const bool gradients_enabled = torch::GradMode::is_enabled() && model.hold_objective->active();
  torch::AutoGradMode grad(gradients_enabled);
  auto caps = pin_caps(model, base);
  for (auto& cap : caps) cap = model.timing_rc_cap_input_tensor(cap.to(x.device()));
  const auto& d = model.data_collections_;
  auto& elmore = *model.op_collections_.elmore_delay_op;
  auto rc = elmore.frozen_gr ? elmore.forward(caps[0], caps[1], caps[2])
    : elmore.forward(x, y, d.conn.net_flat_topo_sort, d.conn.net_flat_topo_sort_start,
    d.conn.pin_fa, d.conn.flat_pin_to_start, d.conn.flat_pin_to, d.conn.flat_pin_from, caps[0], caps[1], caps[2]);
  return {{rc.delays[1], rc.delays[2]}, {rc.impulses[1], rc.impulses[2]}, {rc.loads[1], rc.loads[2]}, caps, gradients_enabled};
}

}  // namespace ecc_placeopt::flows
