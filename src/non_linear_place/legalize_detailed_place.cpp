#include <ecc_placeopt/runtime_profile.h>
// Port of dreamplace/NonLinearPlace.py and BasicPlace.py, legalization and
// detailed placement for place_only:
//   NonLinearPlace._run_standard_legalization           NonLinearPlace.py:415-430
//   __call__ legalize / cell padding / detailed place   NonLinearPlace.py:6636-6943
//   BasicPlace.build_legality_check                     BasicPlace.py:2103-2120
//   ops/m2_legalize/m2_rail_legalization.build_legalization (ordinary path:
//     macro -> greedy -> abacus, greedy retry with more bins)  :273-583
//   BasicPlace.build_detailed_placement (ABCDPlace)     BasicPlace.py:2469-2633
//   __call__ macro legalization (macro_place_flag)      NonLinearPlace.py:6638-6734
//   BasicPlace.build_macro_legalization                 BasicPlace.py:2122-2154
// Not ported, rejected at entry: fence-region legalization, M2 PG rail soft/hybrid legalization and PA refine, row
// segment repair, post-legalization adaptive padding, EGR padding. Fixed
// macro overlap/displacement statistics are observability only.

#include <ecc_placeopt/cell_padding.h>
#include <ecc_placeopt/flows/star_tdp.h>
#include <ecc_placeopt/legalizer.h>
#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/ops/gpugr/gpugr.h>
#include <ecc_placeopt/ops/legality_check/legality_check.h>
#include <ecc_placeopt/ops/macro_legalize/macro_legalize.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/routability/fast_egr_adapter.h>

#include <chrono>
#include <iostream>
#include <stdexcept>

namespace ecc_placeopt {

namespace {

[[noreturn]] void unsupported(const std::string& what) {
  throw std::runtime_error("ecc-placeopt: " + what + " is not migrated yet");
}

double elapsed(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

}  // namespace

void NonLinearPlace::build_legality_check(const MacroPlaceDB& db) {
  legality_check_op = make_legality_check(db, *data_collections);
}

torch::Tensor NonLinearPlace::legalize(const MacroPlaceDB& db, const torch::Tensor& pos_in) {
  return run_ordinary_legalize(db, *data_collections, *legality_check_op, pos_in);
}

torch::Tensor NonLinearPlace::detailed_place(const PlaceOptConfig& cfg, const MacroPlaceDB& db, const torch::Tensor& pos) {
  auto guidance_fn = flows::build_detailed_place_guidance_fn(*this, cfg, db, model.get());
  return run_detailed_placement(cfg, db, *data_collections, *legality_check_op, pos, guidance_fn);
}

void NonLinearPlace::legalize_and_detailed_place(PlaceOptConfig& cfg, MacroPlaceDB& db,
                                                  std::vector<std::shared_ptr<EvalMetrics>>& all_metrics,
                                                  int64_t& iteration) {
  if (cfg.gp.m2_pg_rail_legalization_blockage_flag) unsupported("M2 PG rail legalization");
  if (cfg.gp.m2_pa_refine_flag) unsupported("M2 PA refine");
  if (cfg.gp.egr_padding_flag) unsupported("EGR padding");
  if (cfg.gp.post_legalization_adaptive_padding_flag
      && cfg.gp.post_legalization_padding_rounds > 1) {
    unsupported("post-legalization adaptive padding");
  }
  if (!legality_check_op) build_legality_check(db);
  auto& d = *data_collections;
  std::map<std::string, EvalMetrics::Op> hpwl_ops = {{"hpwl", op_collections.hpwl_op}};

  if (cfg.gp.legalize_flag && cfg.gp.macro_place_flag) {
    // build_macro_legalization: ml(pos.clone(), pos)
    const auto tt = std::chrono::steady_clock::now();
    std::clog << "Start macro legalization\n";
    ops::MacroLegalize ml(d.geom.node_size_x, d.geom.node_size_y, d.geom.num_pins_in_nodes, d.geom.flat_region_boxes,
                          d.geom.flat_region_boxes_start, d.geom.node2fence_region_map, db.xl, db.yl, db.xh, db.yh,
                          db.site_width, db.row_height, db.num_bins_x, db.num_bins_y, db.num_movable_nodes(),
                          db.num_terminal_NIs, db.num_filler_nodes);
    {
      auto result = ml(pos.detach().clone(), pos);
      torch::NoGradGuard no_grad;
      pos.detach().copy_(result);
    }
    if ((cfg.routability.fast_egr_l_shape_flag && cfg.l_shape.l_shape_routability_flag)
        || (cfg.routability.fast_egr_area_adjust_flag && cfg.routability.routability_opt_flag)) {
      if (ops::has_active_idb_design()) {
        ops::write_back_movable_lpos(pos, cfg, db);
      }
      ops::invalidate_fast_egr_sessions(db);
    }
    std::clog << "Macro legalization takes " << elapsed(tt) << " seconds\n";
    auto cur_metric = std::make_shared<EvalMetrics>(iteration);
    all_metrics.push_back(cur_metric);
    cur_metric->evaluate(hpwl_ops, {}, pos, 0);
    std::clog << cur_metric->str() << "\n";
    iteration += 1;
  }
  if (cfg.gp.legalize_flag) {
    const bool skip_when_legal =
        !cfg.gp.global_place_flag && cfg.gp.skip_legalize_if_legal_flag
        && legality_check_op && (*legality_check_op)(pos);
    if (skip_when_legal) {
      std::clog << "Input placement is already legal under active cell widths; skipping redundant legalization\n";
      const int64_t flipped = sync_row_parity_pin_offsets(db, d, pos, &db);
      if (flipped > 0 && model) model->clear_timing_geometry_cache();
      auto cur_metric = std::make_shared<EvalMetrics>(iteration);
      all_metrics.push_back(cur_metric);
      cur_metric->evaluate(hpwl_ops, {}, pos, 0);
      std::clog << cur_metric->str() << "\n";
      iteration += 1;
    } else {
      // _run_standard_legalization (with optional D-metric curvature weights, RowGapBlockages & padding fallback)
      const auto d_metric_opts = build_d_metric_legalize_options(
          cfg, db, model.get(), op_collections.pin_pos_op.get(), pos, d.geom.node_size_x.scalar_type());
      const auto tt = std::chrono::steady_clock::now();
      {
        auto result = run_legalize_with_padding_fallback(
            cfg, db, d, legality_check_op, pos, d_metric_opts ? &*d_metric_opts : nullptr);
        torch::NoGradGuard no_grad;
        pos.detach().copy_(result);
      }
      const int64_t flipped = sync_row_parity_pin_offsets(db, d, pos, &db);
      if (flipped > 0) {
        if (model) model->clear_timing_geometry_cache();
        std::clog << "post-legalization row-parity pin_offset_y sync flipped " << flipped << " cells\n";
      }
      std::clog << "legalization takes " << elapsed(tt) << " seconds\n";
      auto cur_metric = std::make_shared<EvalMetrics>(iteration);
      all_metrics.push_back(cur_metric);
      cur_metric->evaluate(hpwl_ops, {}, pos, 0);
      refresh_timing_metrics(cfg, db, pos.detach(), cur_metric.get());
      if (cfg.timing.with_sta && !cfg.timing.differentiable_timing_obj && model) {
        torch::NoGradGuard no_grad;
        auto timing = model->timing_obj(pos);
        model->wns = timing.wns; model->tns = timing.tns; model->ws = timing.worst; model->ts = timing.total;
        cur_metric->timing.update(model->timing_metric_snapshot());
      }
      std::clog << cur_metric->str() << "\n";
      iteration += 1;
    }
  }
  if (stage_hook) stage_hook("legalize", pos);

  // after_legalization recover node sizes, pins shifts, and positions of cells
  const bool keep_padding_in_dp =
      cfg.gp.detailed_place_flag && cfg.gp.detailed_place_with_padding_flag && cfg.geometry.cell_padding_x > 0.0;
  if (!keep_padding_in_dp) {
    restore_cell_padding_x(cfg, db, d, pos);
    legality_check_op = make_legality_check(db, d);
  }
  // plot placement
  if (cfg.gp.plot_flag) plot(cfg, iteration, pos);

  if (cfg.gp.detailed_place_flag) {
    const auto tt = std::chrono::steady_clock::now();
    struct PaddingRecoveryGuard {
      bool active;
      PlaceOptConfig& cfg;
      MacroPlaceDB& db;
      PlaceDataCollection& data;
      torch::Tensor& pos;
      std::shared_ptr<ops::LegalityCheck>& check_op;
      ~PaddingRecoveryGuard() {
        if (active) {
          recover_active_cell_padding(cfg, db, data, pos);
          check_op = make_legality_check(db, data);
        }
      }
    } guard{keep_padding_in_dp, cfg, db, d, pos, legality_check_op};
    {
      auto result = detailed_place(cfg, db, pos);
      torch::NoGradGuard no_grad;
      pos.detach().copy_(result);
    }
    sync_row_parity_pin_offsets(db, d, pos, &db);
    guard.active = false;
    if (keep_padding_in_dp) {
      recover_active_cell_padding(cfg, db, d, pos);
      legality_check_op = make_legality_check(db, d);
    }
    std::clog << "detailed placement takes " << elapsed(tt) << " seconds\n";
    auto cur_metric = std::make_shared<EvalMetrics>(iteration);
    all_metrics.push_back(cur_metric);
    if (cfg.timing.with_sta && model && last_timing_metrics) {
      cur_metric->timing.wns = last_timing_metrics->wns;
      cur_metric->timing.tns = last_timing_metrics->tns;
      cur_metric->timing.timing_objective = last_timing_metrics->ws;
      const auto& timing = *op_collections.timing_propagation_op;
      cur_metric->timing.slew_violation = timing.last_total_slew_violation;
      cur_metric->timing.cap_violation = timing.last_total_cap_violation;
      cur_metric->timing.leakage = timing.last_total_leakage;
    }
    cur_metric->evaluate(hpwl_ops, {}, pos, 0);
    std::clog << cur_metric->str() << "\n";
    iteration += 1;
    if (stage_hook) stage_hook("detailed_place", pos);
  }
}

}  // namespace ecc_placeopt
