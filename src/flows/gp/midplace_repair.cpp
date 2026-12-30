#include <ecc_placeopt/cell_padding.h>
#include <ecc_placeopt/liberty_dont_use.h>
#include <ecc_placeopt/flows/gp/midplace_repair.h>
#include <ecc_placeopt/flows/place_opt_unified.hpp>
#include <ecc_placeopt/flows/unified_flow_types.hpp>
#include <ecc_placeopt/analysis/local_cone_evaluator.hpp>
#include <ecc_placeopt/analysis/parasitic_estimator.hpp>
#include <ecc_placeopt/analysis/tech_design_scale.hpp>
#include <ecc_placeopt/analysis/utilization_util.hpp>
#include <ecc_placeopt/opt/buffering/spatial_hfn.hpp>
#include <ecc_placeopt/opt/candidates/cell_candidates.hpp>
#include <ecc_placeopt/opt/repair/repeater_tree_opt.hpp>
#include "PlaceoptSession.h"
#include "ieco/eco_session.hpp"

#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/ops/discrete_gradient_topk/runtime_cells.h>
#include <ecc_placeopt/ops/gpugr/gpugr.h>
#include <ecc_placeopt/place_obj.h>
#include <ecc_placeopt/placer.h>
#include <ecc_placeopt/runtime_profile.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace ecc_placeopt::flows {

using Json = Params::Json;

namespace {

void write_midplace_json_atomic(const std::filesystem::path& path, const Json& payload) {
  if (path.empty()) return;
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
  auto tmp = path;
  tmp += ".tmp";
  {
    std::ofstream stream(tmp);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    const bool compact = payload.contains("steps") && payload["steps"].is_array() && payload["steps"].size() > 5;
    stream << (compact ? payload.dump() : payload.dump(2)) << '\n';
  }
  std::filesystem::rename(tmp, path);
}

double scalar_overflow(const EvalMetrics& metric) {
  TORCH_CHECK(metric.overflow.defined(), "midplace metric has undefined overflow");
  return metric.overflow.detach().to(torch::kCPU, torch::kDouble).max().item<double>();
}

Json topology_counts_json(const MacroPlaceDB& placedb, const python_interface::PlaceDB& rawdb) {
  int64_t movable_area_check = 0;
  double movable_area = 0.0;
  const int32_t nm = placedb.num_movable_nodes();
  for (int32_t i = 0; i < nm && i < static_cast<int32_t>(placedb.node_size_x.size()); ++i) {
    movable_area += static_cast<double>(placedb.node_size_x[i]) * static_cast<double>(placedb.node_size_y[i]);
    ++movable_area_check;
  }
  return {
      {"nodes", rawdb.num_nodes},
      {"pins", rawdb.pin_names.size()},
      {"nets", rawdb.net_names.size()},
      {"movable", nm},
      {"movable_density_area", movable_area},
      {"topology_generation", placedb.topology_generation},
  };
}

void write_back_to_rawdb_offline(const torch::Tensor& pos, const PlaceOptConfig& cfg,
                                 const MacroPlaceDB& placedb, python_interface::PlaceDB& rawdb) {
  if (!pos.defined()) return;
  const auto cpu = pos.detach().to(torch::kCPU, torch::kFloat32).contiguous();
  const int64_t nm = placedb.num_movable_nodes();
  const int64_t nn = placedb.num_nodes();
  if (cpu.numel() < nn + nm || rawdb.node_x.size() < static_cast<std::size_t>(nm)) return;
  const float* p = cpu.data_ptr<float>();
  const double left_pad = left_cell_padding_offset(cfg);
  const float unscale = static_cast<float>(1.0 / (cfg.geometry.scale_factor != 0.0 ? cfg.geometry.scale_factor : 1.0));
  const float sx = static_cast<float>(cfg.geometry.shift_factor[0]);
  const float sy = static_cast<float>(cfg.geometry.shift_factor[1]);
  for (int64_t i = 0; i < nm; ++i) {
    float xi = p[i];
    float yi = p[nn + i];
    if (left_pad > 0.0) xi += static_cast<float>(left_pad);
    rawdb.node_x[i] = static_cast<float>(static_cast<int64_t>(std::nearbyint(xi * unscale + sx)));
    rawdb.node_y[i] = static_cast<float>(static_cast<int64_t>(std::nearbyint(yi * unscale + sy)));
  }
}

void sync_rawdb_coordinates_before_repair(NonLinearPlace& placer, const PlaceOptConfig& cfg,
                                          const MacroPlaceDB& placedb, python_interface::PlaceDB& rawdb,
                                          bool sync_from_idb) {
  if (sync_from_idb) {
    ops::write_back_movable_lpos(placer.pos, cfg, placedb);
  } else {
    write_back_to_rawdb_offline(placer.pos, cfg, placedb, rawdb);
  }
}

}  // namespace

MidplaceConfig MidplaceConfig::from_config(const PlaceOptConfig& cfg) {
  MidplaceConfig mcfg;
  mcfg.overflow = cfg.repair.repair_buffering_midplace_overflow;
  mcfg.mode = cfg.repair.repair_buffering_midplace_mode;
  mcfg.resume_s5b1 = cfg.repair.repair_buffering_midplace_resume_s5b1;
  mcfg.resume_policy = cfg.repair.repair_buffering_midplace_resume_policy;
  mcfg.continue_placement = cfg.repair.repair_buffering_midplace_continue;
  mcfg.max_passes = cfg.repair.repair_buffering_midplace_max_passes;
  mcfg.bounded_steps = cfg.repair.repair_buffering_midplace_bounded_steps;
  mcfg.artifact = cfg.repair.repair_buffering_midplace_artifact;
  mcfg.max_buffer_fraction = cfg.repair.repair_buffering_midplace_max_buffer_fraction;

  const bool cone_opt_mode = cfg.discrete.s5b1_cone_opt_enabled;
  if (cone_opt_mode) {
    mcfg.mode = "s5b1_cone_opt";
    mcfg.resume_s5b1 = false;
    mcfg.resume_policy = "warm_schedule";
    mcfg.continue_placement = true;
    mcfg.bounded_steps = 0;
    mcfg.max_buffer_fraction = cfg.discrete.s5b1_cone_opt_max_buffer_fraction;
  }

  if (!std::isfinite(mcfg.overflow) || mcfg.overflow <= 0.0) {
    throw std::invalid_argument("midplace overflow must be finite and positive");
  }
  if (!std::isfinite(mcfg.max_buffer_fraction) || mcfg.max_buffer_fraction < 0.0 || mcfg.max_buffer_fraction > 1.0) {
    throw std::invalid_argument("midplace requires 0.0 <= max_buffer_fraction <= 1.0");
  }
  if (mcfg.mode != "repair_design" && mcfg.mode != "repair_design_then_timing" &&
      mcfg.mode != "s5b1_cone_opt") {
    throw std::invalid_argument("midplace supports repair_design, repair_design_then_timing, or s5b1_cone_opt");
  }
  if (mcfg.resume_policy != "cold" && mcfg.resume_policy != "warm_schedule") {
    throw std::invalid_argument("midplace resume policy must be cold or warm_schedule");
  }
  if (mcfg.bounded_steps < 0 || mcfg.max_passes < 1) {
    throw std::invalid_argument("midplace requires bounded_steps >= 0 and max_passes >= 1");
  }
  if (!cfg.repair.repair_buffering_midplace_once) {
    throw std::invalid_argument("midplace currently requires once per placement session");
  }
  if (cfg.repair.repair_buffering_midplace_initial_policy != "first_stable_step") {
    throw std::invalid_argument("midplace initial policy must be first_stable_step");
  }
  if (cfg.repair.repair_buffering_midplace_pending_policy != "defer") {
    throw std::invalid_argument("midplace pending policy must be defer");
  }
  if (mcfg.mode == "repair_design_then_timing" && !cfg.repair.repair_buffering_midplace_timing_enable) {
    throw std::invalid_argument("midplace combined mode requires explicit timing_enable");
  }
  if (mcfg.resume_s5b1
      && (mcfg.mode != "repair_design" || !mcfg.continue_placement
          || !cfg.routability.routability_opt_flag || !cfg.discrete.timing_opt_enabled
          || !cfg.discrete.timing_opt_buffering_enabled
          || cfg.discrete.timing_opt_max_windows < 2)) {
    throw std::invalid_argument("midplace resume_s5b1 requires repair_design, routability and at least two S5B1 windows with buffering");
  }
  if (cfg.repair.repair_buffering_enable) {
    throw std::invalid_argument("midplace and terminal repair triggers are mutually exclusive");
  }
  if (!cfg.timing.with_sta || cfg.io.place_io_engine != PlaceIoEngine::Ecc) {
    throw std::invalid_argument("midplace requires timing with the ECC placeio backend");
  }
  if (!cfg.gp.global_place_flag || cfg.gp.macro_place_flag) {
    throw std::invalid_argument("midplace requires cell global placement");
  }
  if (cfg.discrete.placement_sizing_mode != PlacementSizingMode::PlaceOnly) {
    throw std::invalid_argument("midplace currently requires the placement owner, without a joint ECO owner");
  }
  return mcfg;
}

Json MidplaceConfig::to_json() const {
  return {
      {"overflow", overflow},
      {"mode", mode},
      {"resume_s5b1", resume_s5b1},
      {"resume_policy", resume_policy},
      {"continue_placement", continue_placement},
      {"max_passes", max_passes},
      {"bounded_steps", bounded_steps},
      {"artifact", artifact},
      {"max_buffer_fraction", max_buffer_fraction},
  };
}

Json OverflowObservation::to_json() const {
  return {
      {"overflow", overflow},
      {"topology_generation", topology_generation},
      {"cursor", cursor.to_json()},
      {"completed_effective_steps", completed_effective_steps},
      {"total_effective_steps", total_effective_steps},
  };
}

Json MidplaceRequest::to_json() const {
  return {
      {"request_id", request_id},
      {"threshold", threshold},
      {"previous_overflow", previous_overflow ? Json(*previous_overflow) : Json(nullptr)},
      {"crossing", crossing.to_json()},
      {"execution", execution.to_json()},
  };
}

void OverflowTracker::observe_initial(const OverflowObservation& observation) {
  if (!std::isfinite(observation.overflow)) {
    throw std::invalid_argument("midplace initial overflow is not finite");
  }
  previous_overflow = observation.overflow;
  if (observation.overflow <= threshold_) {
    pending = std::make_pair(std::optional<double>(), observation);
  }
}

std::optional<MidplaceRequest> OverflowTracker::observe(const OverflowObservation& observation,
                                                        bool pending_transaction) {
  if (!std::isfinite(observation.overflow)) {
    throw std::invalid_argument("midplace overflow observation is not finite");
  }
  if (consumed) return std::nullopt;
  if (!pending && observation.overflow <= threshold_) {
    pending = std::make_pair(previous_overflow, observation);
  }
  previous_overflow = observation.overflow;
  if (!pending || pending_transaction) return std::nullopt;
  const auto [prev, crossing] = *pending;
  consumed = true;
  return MidplaceRequest{"midplace-1", threshold_, prev, crossing, observation};
}

MidplaceRepairSession::MidplaceRepairSession(PlaceOptConfig& cfg, MacroPlaceDB& placedb,
                                             python_interface::PlaceDB& rawdb,
                                             std::optional<python_interface::PlaceDBTiming>& rawdb_timing,
                                             bool sync_from_idb)
    : config(MidplaceConfig::from_config(cfg)),
      tracker(config.overflow),
      cfg_(cfg),
      placedb_(placedb),
      rawdb_(rawdb),
      rawdb_timing_(rawdb_timing),
      sync_from_idb_(sync_from_idb) {
  objectives_pending_after_repair = cfg.repair.repair_buffering_midplace_objectives_after_repair;
  cfg_.repair.midplace_objectives_pending = objectives_pending_after_repair;
  const bool cone_opt_mode = cfg.discrete.s5b1_cone_opt_enabled;
  if (cone_opt_mode) {
    // S5B1 ConeOpt owns midplace windows; suppress legacy ovf=0.4 repair_design trigger even if
    // template dreamplace_ecc.json still sets repair_buffering_midplace_enable=true.
    tracker.consumed = true;
  }
  const auto budgets = stage_budgets(cfg_.gp.stages);
  total_steps = std::accumulate(budgets.begin(), budgets.end(), int64_t{0});
  const std::filesystem::path rdir =
      (cone_opt_mode && cfg_.io.result_dir.empty())
          ? std::filesystem::path()
          : std::filesystem::path(cfg_.io.result_dir.empty() ? std::string(".") : cfg_.io.result_dir);
  const std::string design = cfg_.io.base_design_name.empty() ? "design" : cfg_.io.base_design_name;
  if (!rdir.empty() && !config.artifact.empty()) {
    artifact_path = rdir / design / config.artifact;
  }
  record = {
      {"artifact", "midplace_repair_handoff"},
      {"artifact_version", 2},
      {"design_name", design},
      {"status", "placement_running"},
      {"config", config.to_json()},
      {"repair_mode", config.mode},
      {"timing_source", "dreamplace_cpp_timing_propagation"},
      {"ecc_sta_run", false},
      {"terminal_status", "not_requested"},
      {"gate_tier", "A"},
      {"gate_status", "pending"},
      {"failure_stage", nullptr},
      {"legality_status", "not_checked_pre_legalize"},
      {"optimizer_restart_policy", config.resume_policy},
      {"continuation_steps_requested", config.bounded_steps},
      {"continuation_steps_completed", 0},
      {"steps", Json::array()},
      {"artifact_path", artifact_path.empty() ? Json(nullptr) : Json(artifact_path.string())},
  };
  write();
}

MidplaceRepairSession::MidplaceRepairSession(PlacementEngine& engine, bool sync_from_idb)
    : MidplaceRepairSession(engine.cfg, engine.placedb, engine.rawdb, engine.rawdb_timing, sync_from_idb) {}

void MidplaceRepairSession::write() const { write_midplace_json_atomic(artifact_path, record); }

void MidplaceRepairSession::runtime_ready(NonLinearPlace& placer, InflationS5B1* cooptimization,
                                          ops::routability::RoutabilityController& controller) {
  cached_fixed_topo_gen_ = -1;
  if (!runtime_pending) {
    // Later S5B1 commits can reorder nodes. Track the first repair's buffers by name in O(N).
    if (!buffers_.empty()) {
      const int64_t nm = placedb_.num_movable_nodes();
      std::unordered_map<std::string_view, int64_t> movable_idx;
      movable_idx.reserve(static_cast<std::size_t>(std::max<int64_t>(0, nm)));
      for (int64_t i = 0; i < nm && i < static_cast<int64_t>(placedb_.node_names.size()); ++i) {
        movable_idx.emplace(placedb_.node_names[i], i);
      }
      for (auto& buffer : buffers_) {
        const auto it = movable_idx.find(buffer.name);
        if (it == movable_idx.end()) throw std::runtime_error("repair buffer vanished from the movable nodes: " + buffer.name);
        buffer.node_id = it->second;
      }
    }
    return;
  }

  // Validate CSR maps match rebuilt PlaceDB.
  auto& dc = *placer.data_collections;
  if (placer.pos.numel() != 2 * placedb_.num_nodes()) {
    throw std::runtime_error("fresh placer position size does not match committed topology");
  }
  if (!torch::isfinite(placer.pos).all().item<bool>()) {
    throw std::runtime_error("fresh placer has non-finite committed positions");
  }

  auto check_i32_map = [&](const char* name, const torch::Tensor& tensor, const std::vector<int32_t>& expected) {
    auto actual = tensor.detach().to(torch::kCPU, torch::kInt32).contiguous();
    TORCH_CHECK(actual.numel() == static_cast<int64_t>(expected.size()), "fresh placer has stale ", name);
    const int32_t* p = actual.data_ptr<int32_t>();
    for (std::size_t i = 0; i < expected.size(); ++i) {
      if (p[i] != expected[i]) throw std::runtime_error(std::string("fresh placer has stale ") + name);
    }
  };
  check_i32_map("pin2node_map", dc.conn.pin2node_map, placedb_.pin2node_map);
  check_i32_map("pin2net_map", dc.conn.pin2net_map, placedb_.pin2net_map);
  check_i32_map("flat_node2pin_map", dc.conn.flat_node2pin_map, placedb_.flat_node2pin_map);
  check_i32_map("flat_node2pin_start_map", dc.conn.flat_node2pin_start_map, placedb_.flat_node2pin_start_map);
  check_i32_map("flat_net2pin_map", dc.conn.flat_net2pin_map, placedb_.flat_net2pin_map);
  check_i32_map("flat_net2pin_start_map", dc.conn.flat_net2pin_start_map, placedb_.flat_net2pin_start_map);

  // Identify newly inserted movable nodes (ignoring synthetic blockage*).
  buffers_.clear();
  auto pos_cpu = placer.pos.detach().to(torch::kCPU, torch::kFloat32).contiguous();
  const float* pos_p = pos_cpu.data_ptr<float>();
  const int64_t nm = placedb_.num_movable_nodes();
  const int64_t nn = placedb_.num_nodes();
  for (int64_t nid = 0; nid < placedb_.num_physical_nodes && nid < static_cast<int64_t>(placedb_.node_names.size()); ++nid) {
    const std::string& name = placedb_.node_names[nid];
    if (previous_names_.count(name) || name.rfind("blockage", 0) == 0) continue;
    if (nid >= nm) {
      throw std::runtime_error("inserted node is not movable: " + name);
    }
    const int32_t pstart = placedb_.flat_node2pin_start_map[nid];
    const int32_t pend = placedb_.flat_node2pin_start_map[nid + 1];
    if (pend - pstart < 2) {
      throw std::runtime_error("inserted buffer is missing pins: " + name);
    }
    buffers_.push_back(InsertedBufferView{name, nid, {pos_p[nid], pos_p[nn + nid]}});
  }

  const int64_t expected_created =
      record.value("repair_created_count", record.value("repair_inserted_count", int64_t{0}));
  if (static_cast<int64_t>(buffers_.size()) != expected_created) {
    throw std::runtime_error("new movable buffer count differs from committed creation count");
  }

  // Validate position seed preservation.
  if (seed_) {
    const int64_t count = placedb_.num_movable_nodes();
    if (static_cast<int64_t>(seed_->movable_node_names.size()) != count) {
      throw std::runtime_error("committed position seed has different movable count");
    }
    for (int64_t i = 0; i < count; ++i) {
      if (placedb_.node_names[i] != seed_->movable_node_names[i]) {
        throw std::runtime_error("committed position seed has different movable namespace");
      }
      if (pos_p[i] != seed_->movable_x[i] || pos_p[nn + i] != seed_->movable_y[i]) {
        throw std::runtime_error("fresh placer did not preserve committed position seed");
      }
    }
    if (!seed_->fixed_positions.empty() && fixed_positions(placedb_, &pos_cpu) != seed_->fixed_positions) {
      throw std::runtime_error("fresh placer did not preserve a fixed position");
    }
  }

  record["s5b1_inflation_state"] = schedule.restore(cooptimization, controller);
  record["inflated_geometry_restore"] = schedule.restore_inflated_geometry(placer, placedb_, cooptimization);
  record["position_seed_consumed"] = !placedb_.pending_continuation_seed.has_value();
  runtime_pending = false;
  record["status"] = "placement_continuing";
  write();
}

void MidplaceRepairSession::observe_initial(const EvalMetrics& metric, const PlacementCursor& cursor) {
  if (initial_observed || completed_steps > 0) return;
  initial_observed = true;
  const OverflowObservation obs{scalar_overflow(metric), placedb_.topology_generation, cursor, 0, total_steps};
  tracker.observe_initial(obs);
  record["initial_observation"] = obs.to_json();
}

GpRunOutcome MidplaceRepairSession::after_step(NonLinearPlace& placer, PlaceObj& model, const EvalMetrics& metric,
                                               const PlacementCursor& cursor, double elapsed_ms, bool pending_transaction) {
  ECC_PLACEOPT_PROFILE_SCOPE("gp.midplace_after_step");
  const double overflow = scalar_overflow(metric);
  observe_initial(metric, cursor);
  completed_steps += 1;

  if (active) {
    continuation_steps += 1;
    const bool checkpoint = (config.bounded_steps > 0 || continuation_steps == 1 ||
                             continuation_steps == 5 || continuation_steps == 20 ||
                             continuation_steps % 50 == 0);
    record["continuation_steps_completed"] = continuation_steps;

    if (!checkpoint) {
      // Fast path for non-checkpoint production steps: zero D2H copy, zero per-buffer .item() syncs, zero disk JSON I/O.
      has_last_step_summary_ = true;
      last_step_num_ = continuation_steps;
      last_step_raw_iter_ = cursor.raw_iteration;
      last_step_overflow_ = overflow;
      last_step_wall_ms_ = elapsed_ms;
      last_step_timing_enabled_ = model.use_timing_obj;
      last_step_routability_enabled_ = model.use_l_shape_routability;
      last_step_objective_.reset();
      last_step_hpwl_.reset();
      return GpRunOutcome::kCompleted;
    }

    if (!torch::isfinite(placer.pos).all().item<bool>()) {
      throw std::runtime_error("post-handoff optimizer produced non-finite positions");
    }

    // Build/refresh cached fixed-position tensors on pos.device() once per topology generation.
    const int64_t nn = placedb_.num_nodes();
    if (cached_fixed_topo_gen_ != placedb_.topology_generation || cached_fixed_device_ != placer.pos.device()) {
      const int64_t nm = placedb_.num_movable_nodes();
      const int64_t nphys = placedb_.num_physical_nodes;
      std::unordered_set<std::string_view> movable_names;
      movable_names.reserve(static_cast<std::size_t>(std::max<int64_t>(0, nm)));
      for (int64_t i = 0; i < nm && i < static_cast<int64_t>(placedb_.node_names.size()); ++i) {
        movable_names.insert(placedb_.node_names[i]);
      }
      std::vector<int64_t> fix_idx;
      std::vector<float> fix_x, fix_y;
      fix_idx.reserve(static_cast<std::size_t>(std::max<int64_t>(0, nphys - nm)));
      fix_x.reserve(static_cast<std::size_t>(std::max<int64_t>(0, nphys - nm)));
      fix_y.reserve(static_cast<std::size_t>(std::max<int64_t>(0, nphys - nm)));
      for (int64_t i = nm; i < nphys && i < static_cast<int64_t>(placedb_.node_names.size()); ++i) {
        const std::string& name = placedb_.node_names[i];
        if (name.rfind("blockage", 0) == 0 || movable_names.count(name)) continue;
        fix_idx.push_back(i);
        fix_x.push_back(placedb_.node_x[i]);
        fix_y.push_back(placedb_.node_y[i]);
      }
      cached_fixed_count_ = static_cast<int64_t>(fix_idx.size());
      const auto dev = placer.pos.device();
      cached_fixed_indices_ = torch::tensor(fix_idx, torch::kLong).to(dev);
      cached_fixed_x_ = torch::tensor(fix_x, torch::kFloat32).to(dev);
      cached_fixed_y_ = torch::tensor(fix_y, torch::kFloat32).to(dev);
      cached_fixed_device_ = dev;
      cached_fixed_topo_gen_ = placedb_.topology_generation;
    }
    if (cached_fixed_count_ > 0) {
      const auto pos_f32 = placer.pos.detach().to(torch::kFloat32);
      const bool fixed_ok =
          torch::equal(pos_f32.narrow(0, 0, nn).index_select(0, cached_fixed_indices_), cached_fixed_x_) &&
          torch::equal(pos_f32.narrow(0, nn, nn).index_select(0, cached_fixed_indices_), cached_fixed_y_);
      if (!fixed_ok) {
        throw std::runtime_error("post-handoff optimizer moved a fixed position");
      }
    }

    auto& dc = *placer.data_collections;
    const auto pos_cpu = placer.pos.detach().to(torch::kCPU, torch::kFloat32).contiguous();
    const float* pos_p = pos_cpu.data_ptr<float>();
    const auto sx_cpu = dc.geom.node_size_x.detach().to(torch::kCPU, torch::kFloat32).contiguous();
    const auto sy_cpu = dc.geom.node_size_y.detach().to(torch::kCPU, torch::kFloat32).contiguous();
    const float* sx_p = sx_cpu.data_ptr<float>();
    const float* sy_p = sy_cpu.data_ptr<float>();

    const bool detailed_buf_json = (config.bounded_steps > 0 || continuation_steps == 1 || buffers_.size() <= 128);
    Json buf_pos = Json::array();
    int64_t moved_count = 0;
    int64_t inside_count = 0;
    for (const auto& entry : buffers_) {
      const double x = pos_p[entry.node_id];
      const double y = pos_p[nn + entry.node_id];
      const double w = sx_p[entry.node_id];
      const double h = sy_p[entry.node_id];
      const bool moved = (x != entry.seed_position[0] || y != entry.seed_position[1]);
      const bool inside = (placedb_.xl <= x && x <= placedb_.xh - w + 1e-6 &&
                           placedb_.yl <= y && y <= placedb_.yh - h + 1e-6);
      if (moved) ++moved_count;
      if (inside) ++inside_count;
      if (detailed_buf_json) {
        buf_pos.push_back({{"name", entry.name},
                           {"position", {x, y}},
                           {"moved", moved},
                           {"inside_placement_boundary", inside}});
      }
    }

    Json step_rec = {
        {"step", continuation_steps},
        {"raw_iteration", cursor.raw_iteration},
        {"post_step_overflow", overflow},
        {"wall_ms", elapsed_ms},
        {"timing_objective_enabled", model.use_timing_obj},
        {"routability_objective_enabled", model.use_l_shape_routability},
        {"fixed_positions_checked", cached_fixed_count_},
        {"buffer_summary", {{"count", buffers_.size()}, {"moved", moved_count}, {"inside_placement_boundary", inside_count}}},
    };
    if (detailed_buf_json) {
      step_rec["buffer_positions"] = std::move(buf_pos);
    }
    if (metric.objective.defined()) step_rec["objective"] = metric.objective.detach().to(torch::kCPU).item<double>();
    if (metric.hpwl.defined()) step_rec["hpwl"] = metric.hpwl.detach().to(torch::kCPU).item<double>();
    latest_step_ = step_rec;
    has_latest_step_ = true;
    has_last_step_summary_ = false;

    record["steps"].push_back(step_rec);
    if (continuation_steps == 1) {
      record["first_post_handoff_step"] = step_rec;
      record["gate_status"] = "passed";
    }
    write();

    if (config.bounded_steps > 0 && continuation_steps >= config.bounded_steps) {
      bool any_moved = false;
      for (const auto& s : record["steps"]) {
        if (s.contains("buffer_positions")) {
          for (const auto& b : s["buffer_positions"]) {
            if (b.value("moved", false)) any_moved = true;
          }
        }
      }
      if (!buffers_.empty() && !any_moved) {
        throw std::runtime_error("inserted buffers did not participate in bounded position updates");
      }
      if (latest_step_.contains("buffer_positions")) {
        for (const auto& b : latest_step_["buffer_positions"]) {
          if (!b.value("inside_placement_boundary", true)) {
            record["failure_stage"] = "post_handoff_boundary_failed";
            throw std::runtime_error("inserted buffer left the placement boundary");
          }
        }
      }
      record["status"] = "bounded_completed";
      record["gate_tier"] = "B";
      record["gate_status"] = "passed";
      write();
      return GpRunOutcome::kBoundedStop;
    }
    return GpRunOutcome::kCompleted;
  }

  if (defers_to_first_inflation_window(placer)) {
    tracker.previous_overflow = overflow;
    return GpRunOutcome::kCompleted;
  }

  const OverflowObservation obs{overflow, placedb_.topology_generation, cursor, completed_steps, total_steps};
  auto req = tracker.observe(obs, pending_transaction);
  if (req) {
    return execute(placer, model, *req, /*consume_inflation_window=*/false, nullptr);
  } else if (tracker.pending) {
    record["status"] = "repair_handoff_pending";
    record["pending_crossing"] = tracker.pending->second.to_json();
    write();
  }
  return GpRunOutcome::kCompleted;
}

bool MidplaceRepairSession::defers_to_first_inflation_window(const NonLinearPlace& placer) const {
  if (active) return false;
  if (cfg_.discrete.s5b1_cone_opt_enabled) return false;
  if (!cfg_.routability.routability_opt_flag) return false;
  return placer.inflation_s5b1 != nullptr;
}

bool MidplaceRepairSession::supports_inflation_window_repair_timing(const NonLinearPlace& placer) const {
  if (config.resume_s5b1) return false;
  if (!cfg_.routability.routability_opt_flag) return false;
  if (!cfg_.discrete.timing_opt_buffering_enabled) return false;
  return placer.inflation_s5b1 != nullptr;
}

bool MidplaceRepairSession::supports_s5b1_cone_opt(const NonLinearPlace& /*placer*/) const {
  if (!cfg_.discrete.s5b1_cone_opt_enabled) return false;
  if (!cfg_.routability.routability_opt_flag) return false;
  return cone_opt_windows_executed < cfg_.discrete.s5b1_cone_opt_max_windows;
}

bool MidplaceRepairSession::s5b1_cone_opt_waiting_cooldown(int64_t raw_iteration) const {
  if (!cfg_.discrete.s5b1_cone_opt_enabled) return false;
  if (cone_opt_windows_executed <= 0 ||
      cone_opt_windows_executed >= cfg_.discrete.s5b1_cone_opt_max_windows) {
    return false;
  }
  return cone_opt_last_window_raw_iter >= 0 &&
         (raw_iteration - cone_opt_last_window_raw_iter) < 15;
}

bool MidplaceRepairSession::should_stop_tail_inflation() const {
  if (!cfg_.discrete.s5b1_cone_opt_enabled) return false;
  if (cone_opt_windows_executed < cfg_.discrete.s5b1_cone_opt_max_windows) return false;
  if (!cone_opt_last_exact_egr_overflow.has_value()) return false;
  const double ovf = *cone_opt_last_exact_egr_overflow;
  // Require both low total overflow (<= max(50, 0.5% of nets)) and absence of severe
  // localized hotspot overflow, OR natural convergence when consecutive inflation stops helping.
  const double thresh =
      std::max(50.0, 0.005 * static_cast<double>(std::max<int64_t>(0, cone_opt_last_exact_egr_nets)));
  if (ovf <= thresh && cone_opt_last_exact_egr_max_gcell_overflow <= 2.0) {
    return true;
  }
  if (cone_opt_prev_exact_egr_overflow.has_value() &&
      *cone_opt_prev_exact_egr_overflow > 0.0 &&
      ovf >= 0.92 * (*cone_opt_prev_exact_egr_overflow) &&
      cone_opt_last_exact_egr_max_gcell_overflow <= 2.0) {
    return true;
  }
  return false;
}

GpRunOutcome MidplaceRepairSession::replace_first_inflation_window(NonLinearPlace& placer, PlaceObj& model,
                                                           const std::shared_ptr<EvalMetrics>& metric,
                                                           const PlacementCursor& cursor) {
  if (active || tracker.consumed) return GpRunOutcome::kCompleted;
  const double overflow = metric && metric->overflow.defined()
                              ? scalar_overflow(*metric)
                              : (model.overflow.defined() ? model.overflow.detach().to(torch::kCPU).max().item<double>()
                                                        : config.overflow);
  const double threshold = cfg_.routability.node_area_adjust_overflow;
  const OverflowObservation obs{overflow, placedb_.topology_generation, cursor, completed_steps, total_steps};
  const auto previous = tracker.previous_overflow;
  tracker.previous_overflow = overflow;
  tracker.consumed = true;
  const MidplaceRequest req{"midplace-1", threshold, previous, obs, obs};
  return execute(placer, model, req, /*consume_inflation_window=*/true, metric);
}

GpRunOutcome MidplaceRepairSession::after_inflation_window(NonLinearPlace& placer, PlaceObj& model,
                                                           const std::shared_ptr<EvalMetrics>& metric,
                                                           const PlacementCursor& cursor, int64_t window_index,
                                                           const analysis::PhysicalFieldPort* external_field,
                                                           bool area_adjusted) {
  const bool use_cone_opt = supports_s5b1_cone_opt(placer);
  if (!use_cone_opt && !supports_inflation_window_repair_timing(placer)) {
    return GpRunOutcome::kCompleted;
  }
  if (use_cone_opt) {
    if (cone_opt_windows_executed > 0) {
      const bool iter_ready = (cone_opt_last_window_raw_iter < 0 ||
                               cursor.raw_iteration - cone_opt_last_window_raw_iter >= 15);
      const bool round_spaced = (area_adjusted && cone_opt_last_inflation_round >= 0 &&
                                 window_index - cone_opt_last_inflation_round >= 2);
      if (!iter_ready && !round_spaced) {
        return GpRunOutcome::kCompleted;
      }
    }
    cone_opt_windows_executed += 1;
    cone_opt_last_window_raw_iter = cursor.raw_iteration;
    cone_opt_last_inflation_round = window_index;
  }
  const double overflow = metric && metric->overflow.defined()
                              ? scalar_overflow(*metric)
                              : (model.overflow.defined() ? model.overflow.detach().to(torch::kCPU).max().item<double>()
                                                        : config.overflow);
  const double threshold = cfg_.routability.node_area_adjust_overflow;
  const OverflowObservation obs{overflow, placedb_.topology_generation, cursor, completed_steps, total_steps};
  const auto previous = tracker.previous_overflow;
  tracker.previous_overflow = overflow;
  const int64_t eff_window = use_cone_opt ? cone_opt_windows_executed : window_index;
  const std::string req_id =
      (use_cone_opt ? "s5b1-coneopt-w" : "midplace-w") + std::to_string(eff_window);
  const std::string subdir =
      (use_cone_opt ? "s5b1-coneopt-w" : "midplace-repair-w") + std::to_string(eff_window);
  const std::string mode_name =
      use_cone_opt ? (cone_opt_windows_executed == 1 ? "s5b1_cone_opt_w1" : "s5b1_cone_opt")
                   : "repair_timing";
  const MidplaceRequest req{req_id, threshold, previous, obs, obs};
  return execute(placer, model, req, /*consume_inflation_window=*/false, metric, mode_name,
                 subdir, eff_window, external_field, area_adjusted);
}

bool MidplaceRepairSession::can_sync_size_only_inplace(const NonLinearPlace& placer) const {
  if (!placer.data_collections) return false;
  const auto& dc = *placer.data_collections;
  return dc.sizing.inst_cell_id.defined() && dc.geom.node_size_x.defined()
      && dc.geom.node_size_y.defined() && dc.geom.node_areas.defined()
      && dc.sizing.flat_libcell_width.defined() && dc.sizing.flat_libcell_height.defined();
}

Json MidplaceRepairSession::sync_size_only_runtime(NonLinearPlace& placer, PlaceObj& model,
                                                   const RepairBufferingStageResult& stage) {
  auto& dc = *placer.data_collections;
  std::vector<int64_t> inst_ids = stage.resized_node_ids;
  std::vector<int64_t> cell_ids = stage.resized_target_cell_ids;
  const double cap = placer.inflation_s5b1 && placer.inflation_s5b1->capacity > 0.0
                         ? placer.inflation_s5b1->capacity
                         : std::max(placedb_.area() - placedb_.total_fixed_node_area, placedb_.total_space_area);
  const auto before = capture_area(dc, placedb_, 0.0, cap);
  ops::SizingWindowGeometry geometry(dc, placedb_, placer.pos);
  torch::Tensor pin_inflate_x, pin_inflate_y;
  if (dc.geom.original_pin_offset_x.defined() && dc.geom.pin_offset_x.defined()) {
    pin_inflate_x = (dc.geom.pin_offset_x - dc.geom.original_pin_offset_x).detach().clone();
  }
  if (dc.geom.original_pin_offset_y.defined() && dc.geom.pin_offset_y.defined()) {
    pin_inflate_y = (dc.geom.pin_offset_y - dc.geom.original_pin_offset_y).detach().clone();
  }
  auto* timing_op = placer.op_collections.timing_propagation_op.get();
  Json result = ops::sync_runtime_cells(cfg_, inst_ids, cell_ids, {}, {}, dc, placedb_, timing_op, &model,
                                        &geometry, "delta", runtime_arc_cache_);
  {
    torch::NoGradGuard no_grad;
    if (pin_inflate_x.defined()) dc.geom.original_pin_offset_x.copy_(dc.geom.pin_offset_x - pin_inflate_x);
    if (pin_inflate_y.defined()) dc.geom.original_pin_offset_y.copy_(dc.geom.pin_offset_y - pin_inflate_y);
    if (placer.inflation_s5b1) {
      auto& owner = placer.inflation_s5b1->owner();
      if (owner.native_cell_ids().defined()) {
        owner.native_cell_ids().copy_(dc.sizing.inst_cell_id.detach().to(owner.native_cell_ids().device()));
      }
    }
  }
  const auto after = capture_area(dc, placedb_, 0.0, cap);
  for (const int64_t nid : inst_ids) {
    if (nid >= 0 && static_cast<size_t>(nid) < rawdb_.node_master_names.size() &&
        static_cast<size_t>(nid) < placedb_.node_master_names.size()) {
      placedb_.node_master_names[static_cast<size_t>(nid)] =
          rawdb_.node_master_names[static_cast<size_t>(nid)];
    }
  }
  placedb_.total_movable_node_area = after.movable;
  placedb_.total_filler_node_area = after.filler;
  if (placer.inflation_state && placer.inflation_state->target_area) {
    placer.inflation_state->target_area = after.movable + after.filler;
  }
  model.refresh_routability_operators();
  model.refresh_after_geometry_change();
  result["area"] = {
      {"before", {{"movable", before.movable}, {"filler", before.filler}, {"capacity", before.capacity}}},
      {"after", {{"movable", after.movable}, {"filler", after.filler}, {"capacity", after.capacity}}},
  };
  return result;
}

GpRunOutcome MidplaceRepairSession::execute(NonLinearPlace& placer, PlaceObj& model, const MidplaceRequest& request,
                                           bool consume_inflation_window, const std::shared_ptr<EvalMetrics>& metric,
                                           const std::optional<std::string>& mode_override,
                                           const std::optional<std::string>& artifact_subdir,
                                           std::optional<int64_t> window_index,
                                           const analysis::PhysicalFieldPort* external_field,
                                           bool area_adjusted) {
  const std::string repair_mode = mode_override.value_or(config.mode);
  record["status"] = "repair_executing";
  record["request"] = request.to_json();
  record["trigger_overflow"] = request.crossing.overflow;
  record["trigger_threshold"] = request.threshold;
  record["pre_counts"] = topology_counts_json(placedb_, rawdb_);

  previous_names_.clear();
  for (const auto& name : placedb_.node_names) previous_names_.insert(name);

  schedule.capture(placer, &model, request.execution.cursor.stage, /*consume_inflation_window=*/false,
                   std::nullopt, nullptr, &request.execution.cursor, metric);
  schedule.area_adjusted_at_window = area_adjusted;
  const auto old_seed = capture_fillers(placedb_, placer.pos);
  std::optional<MacroPlaceDB::WarmScheduleState> warm;
  if (config.resume_policy == "warm_schedule") {
    warm = capture_warm_schedule_state(&model);
  }
  write();

  if (placer.inflation_s5b1) {
    record["placement_sizing_sync"] = placer.inflation_s5b1->sync_native_sizing();
  }
  sync_rawdb_coordinates_before_repair(placer, cfg_, placedb_, rawdb_, sync_from_idb_);

  RepairBufferingOverrides stage_overrides = cfg_.repair.overrides;
  const bool is_cone_opt_mode = (repair_mode == "s5b1_cone_opt" || repair_mode == "s5b1_cone_opt_w1");
  // When deferred_midplace_opt dissolved GP0 SpatialHFN before cold Fine GP (GP1),
  // synthesize fresh spatially-clustered HFN trees here at S5B1 W1 using the real
  // spread, timing-driven GP1 coordinates before RepairDesign + ConeOpt run.
  int64_t hfn_created = 0;
  uint32_t hfn_byp_wins = 0;
  bool hfn_mutated = false;
  if (repair_mode == "s5b1_cone_opt_w1" &&
      cfg_.discrete.s5b1_cone_opt_deferred_midplace &&
      sync_from_idb_) {
    ieco::EcoSession hfn_sess;
    if (hfn_sess.design().attachFromCurrentIdm()) {
      auto& hdes_chk = hfn_sess.design();
      bool has_existing_midhfn = false;
      for (ieco::InstId i = 0; i < hdes_chk.numInstSlots(); ++i) {
        if (!hdes_chk.isInstAlive(i)) continue;
        if (hdes_chk.instName(i).rfind("midhfn", 0) == 0) {
          has_existing_midhfn = true;
          break;
        }
      }
      if (has_existing_midhfn) {
        std::clog << "[S5B1-W1-HFN] skipped: GP0/midplace SpatialHFN trees already co-placed in GP1\n";
      } else {
        bool hfn_timing_ok = false;
        bool hfn_used_opensta = false;
        if (cfg_.discrete.s5b1_cone_opt_use_opensta &&
            ieco::TimingView::isOpenStaAvailable() &&
            !cfg_.io.design_inputs.lib_paths.empty() &&
            !cfg_.io.design_inputs.sdc_path.empty()) {
          ieco::OpenStaAttachConfig ocfg;
          for (const auto& lp : cfg_.io.design_inputs.lib_paths) {
            ocfg.max_lib_paths.push_back(lp.string());
          }
          ocfg.sdc_path = cfg_.io.design_inputs.sdc_path;
          ocfg.top_module_name = !cfg_.discrete.s5b1_cone_opt_top_module.empty()
                                     ? cfg_.discrete.s5b1_cone_opt_top_module
                                     : cfg_.io.base_design_name;
          ocfg.thread_count = std::max(1, cfg_.discrete.s5b1_cone_opt_sta_threads);
          ocfg.propagate_all_clocks = false;
          hfn_timing_ok = hfn_sess.timing().attachFromOpenSta(ocfg);
          hfn_used_opensta = hfn_timing_ok;
        }
        if (!hfn_timing_ok) {
          hfn_timing_ok = hfn_sess.timing().attachFromCurrentIsta();
        }
        if (hfn_timing_ok) {
          auto& hdes = hfn_sess.design();
          if (!hfn_used_opensta && !cfg_.io.design_inputs.lib_paths.empty()) {
            const auto lib_flags = scan_liberty_dont_use_cells(cfg_.io.design_inputs.lib_paths);
            for (ieco::MasterId mid = 0; mid < hdes.numMasters(); ++mid) {
              const std::string mname(hdes.masterName(mid));
              if (lib_flags.dont_use_cells.count(mname) > 0 ||
                  lib_flags.dont_touch_cells.count(mname) > 0) {
                hdes.setDontUseMaster(mid, true);
              }
            }
          }
          if (!cfg_.discrete.s5b1_cone_opt_dont_use.empty()) {
            applyDontUsePatterns(hdes, cfg_.discrete.s5b1_cone_opt_dont_use);
          }
          analysis::ParasiticEstimatorOptions pe_opts;
          UnifiedFlowConfig rc_cfg;
          if (!cfg_.discrete.s5b1_cone_opt_sizer_config.empty() &&
              loadSizerRcConfigJson(cfg_.discrete.s5b1_cone_opt_sizer_config, hdes, rc_cfg)) {
            pe_opts.layer_rc_override = rc_cfg.setup_layer_rc;
            pe_opts.early_layer_rc_override = rc_cfg.hold_layer_rc;
            pe_opts.captbl_file = rc_cfg.captbl_file;
            pe_opts.early_captbl_file = rc_cfg.early_captbl_file;
            pe_opts.signal_res_ohm_per_m = rc_cfg.setup_place_res_ohm_per_m;
            pe_opts.signal_cap_f_per_m = rc_cfg.setup_place_cap_f_per_m;
            pe_opts.early_signal_res_ohm_per_m = rc_cfg.hold_place_res_ohm_per_m;
            pe_opts.early_signal_cap_f_per_m = rc_cfg.hold_place_cap_f_per_m;
          }
          if (!cfg_.discrete.s5b1_cone_opt_captbl_file.empty()) {
            pe_opts.captbl_file = cfg_.discrete.s5b1_cone_opt_captbl_file;
          }
          if (!cfg_.discrete.s5b1_cone_opt_early_captbl_file.empty()) {
            pe_opts.early_captbl_file = cfg_.discrete.s5b1_cone_opt_early_captbl_file;
          }
          (void)syncClockNetFlagsFromTiming(hdes, hfn_sess.timing());
          analysis::ParasiticEstimator hfn_pe(hdes, hfn_sess.timing(), nullptr, pe_opts);
          UnifiedFlowConfig hfn_gr_cfg = rc_cfg;
          hfn_gr_cfg.use_exact_egr = cfg_.discrete.s5b1_cone_opt_use_exact_egr;
          hfn_gr_cfg.enable_early_exact_egr = cfg_.discrete.s5b1_cone_opt_use_exact_egr;
          hfn_gr_cfg.min_route_layer = cfg_.discrete.s5b1_cone_opt_min_route_layer;
          hfn_gr_cfg.max_route_layer = cfg_.discrete.s5b1_cone_opt_max_route_layer;
          hfn_gr_cfg.rt_config_file = cfg_.discrete.s5b1_cone_opt_rt_config;
          hfn_gr_cfg.opensta_config.thread_count =
              std::max(1, cfg_.discrete.s5b1_cone_opt_sta_threads);
          EarlyExactEgrScope hfn_early_gr(
              hfn_sess, hfn_pe, hfn_gr_cfg, /*route_clock_nets=*/false, "s5b1_w1_hfn");
          if (!hfn_early_gr.active()) {
            hfn_pe.estimateAllPlacementRc(/*include_clocks=*/false);
            hfn_sess.timing().updateIncremental();
          }
          const uint32_t alive_pre_hfn = hdes.aliveInstCount();
          const double util_now = analysis::computePlaceableUtilization(hdes);
          const bool dense_w1 = (util_now >= 0.80);
          const double max_u = cfg_.discrete.s5b1_cone_opt_max_utilization > 0.0
                                   ? cfg_.discrete.s5b1_cone_opt_max_utilization
                                   : 0.94;
          const auto hfn_cts_res = computePreCtsUtilizationReserve(
              hdes, hfn_sess.timing(), std::min(0.98, max_u + 0.02));
          const double hfn_growth_ceiling = std::min(max_u, hfn_cts_res.growth_ceiling);
          opt::SpatialHfnOptions hfn_opts;
          hfn_opts.compact_area_mode = dense_w1;
          hfn_opts.enable_two_tier_area_hfn = true;
          hfn_opts.allow_inverter_tree = true;
          hfn_opts.hfn_fanout_threshold = 32;
          hfn_opts.leaf_max_fanout = dense_w1 ? 24u : 16u;
          hfn_opts.trunk_max_fanout = dense_w1 ? 12u : 8u;
          hfn_opts.max_utilization =
              std::min(hfn_growth_ceiling, std::max(util_now + 0.06, std::min(0.88, hfn_growth_ceiling)));
          hfn_opts.respect_dont_use = true;
          hfn_opts.respect_dont_touch = true;
          const auto hres = opt::runSpatialHfnSynthesis(hfn_sess, hfn_pe, hfn_opts);
          hdes.reconnectSupplies();
          if (hfn_early_gr.active()) {
            hfn_early_gr.sync(/*max_ovf_iters=*/1);
          } else {
            hfn_pe.estimateAllPlacementRc(/*include_clocks=*/false);
            hfn_sess.timing().updateIncremental();
          }
          const float wns_p1_ps = hfn_sess.timing().globalMetrics().setup_wns * 1e12f;

          // Zero-demolition CriticalBranchBypass right after bulk HFN clears -10..-44ns
          // unbuffered slew artifacts, rescuing any critical sink buried 2-4 levels deep.
          if (std::isfinite(wns_p1_ps) && wns_p1_ps < -10.0f) {
            const auto hfn_scale = analysis::TechDesignScale::calibrate(hdes, hfn_sess.timing());
            opt::CellCandidates hfn_cands;
            hfn_cands.build(hdes, hfn_sess.timing(), /*respect_dont_use=*/true);
            analysis::LocalConeEvaluator hfn_eval(hfn_sess, hfn_pe, nullptr);
            const double post_hfn_util = analysis::computePlaceableUtilization(hdes);
            opt::RepeaterTreeOptOptions byp_opts;
            byp_opts.max_utilization = std::min(max_u, std::max(post_hfn_util, hfn_growth_ceiling));
            byp_opts.use_gr_routes = false;
            byp_opts.check_hold = false;
            byp_opts.hold_margin_s = -1.0f;
            byp_opts.enable_dissolve = false;
            byp_opts.enable_parallel_single = false;
            byp_opts.enable_balanced_inv_tree = false;
            byp_opts.enable_balanced_buf_tree = false;
            byp_opts.enable_super_sink_dp = false;
            byp_opts.enable_compact_hfn_tree = false;
            byp_opts.enable_dual_polarity_vg = false;
            byp_opts.enable_critical_branch_bypass = true;
            byp_opts.include_unbuffered_hfn = false;
            byp_opts.only_area_neutral_rebuilds = (post_hfn_util >= hfn_growth_ceiling);
            byp_opts.max_commits = 16;
            const auto byp_res = opt::runRepeaterTreeOpt(hfn_eval, hfn_scale, hfn_cands, byp_opts);
            hfn_byp_wins = byp_res.critical_bypass_wins;
            if (hfn_byp_wins > 0) {
              hdes.reconnectSupplies();
              if (hfn_early_gr.active()) {
                hfn_early_gr.sync(/*max_ovf_iters=*/1);
              } else {
                hfn_pe.estimateAllPlacementRc(/*include_clocks=*/false);
                hfn_sess.timing().updateIncremental();
              }
            }
          }
          const float wns_p2_ps = hfn_sess.timing().globalMetrics().setup_wns * 1e12f;
          const uint32_t alive_post_hfn = hdes.aliveInstCount();
          hfn_created = std::max<int64_t>(0, static_cast<int64_t>(alive_post_hfn) - static_cast<int64_t>(alive_pre_hfn));
          hfn_mutated = (hfn_created > 0) || (hres.nets_rebuilt > 0) || (hres.buffers_inserted > 0) ||
                        (hres.icg_upsized > 0) || (hfn_byp_wins > 0);
          std::clog << "[S5B1-W1-HFN] synthesized fresh SpatialHFN at GP1 coordinates: rebuilt="
                    << hres.nets_rebuilt << " icg_upsized=" << hres.icg_upsized
                    << " bufs=" << hfn_created << " byp=" << hfn_byp_wins
                    << " wns=" << wns_p1_ps << "->" << wns_p2_ps << "ps"
                    << " util=" << (util_now * 100.0) << "%->"
                    << (analysis::computePlaceableUtilization(hdes) * 100.0) << "%\n";
        }
      }
      hfn_sess.flushAllAndDetach();
    }
  }
  if (repair_mode == "repair_timing" || repair_mode == "repair_design_then_timing" ||
      is_cone_opt_mode) {
    if (window_index && config.max_buffer_fraction > 0.0
        && stage_overrides.max_buffers.value_or(0) <= 0
        && stage_overrides.max_buffer_fraction.value_or(0.0) <= 0.0) {
      stage_overrides.max_buffer_fraction = config.max_buffer_fraction;
    }
  }

  const bool can_inplace = can_sync_size_only_inplace(placer) && !hfn_mutated;
  const std::filesystem::path sub_dir =
      artifact_path.empty() ? std::filesystem::path()
                            : artifact_path.parent_path() / artifact_subdir.value_or("midplace-repair");

  const auto stage = run_repair_buffering_stage(
      cfg_, placedb_, rawdb_, rawdb_timing_, repair_mode, config.max_passes, stage_overrides, sub_dir, {},
      request.execution.topology_generation, /*skip_size_only_rebuild=*/can_inplace,
      /*defer_rebuild=*/false, sync_from_idb_, external_field);

  if (hfn_mutated && !stage.rebuilt && sync_from_idb_) {
    if (cfg_.timing.with_sta && ecc_placeopt_native::placeTimingActive() &&
        !cfg_.io.design_inputs.lib_paths.empty()) {
      prepare_place_timing(cfg_);
    }
    python_interface::PlaceDBOptions db_opts;
    db_opts.with_sta = false;
    db_opts.include_clock_nets = true;
    rawdb_ = ecc_placeopt_native::buildPlaceDB(db_opts);
    if (cfg_.timing.with_sta && ecc_placeopt_native::placeTimingActive()) {
      const bool model_only = cfg_.io.design_inputs.timing_mode.empty() ||
                              cfg_.io.design_inputs.timing_mode == "model_only";
      rawdb_timing_ = ecc_placeopt_native::buildPlaceDBTiming(rawdb_, model_only);
    }
    placedb_.rebuild(cfg_, rawdb_, rawdb_timing_ ? &*rawdb_timing_ : nullptr);
  }

  record["repair"] = stage.json;
  if (is_cone_opt_mode && stage.exact_egr_overflow.has_value()) {
    cone_opt_prev_exact_egr_overflow = cone_opt_last_exact_egr_overflow;
    cone_opt_last_exact_egr_overflow = stage.exact_egr_overflow;
    cone_opt_last_exact_egr_nets = stage.exact_egr_routed_nets;
    cone_opt_last_exact_egr_max_gcell_overflow = stage.exact_egr_max_gcell_overflow;
  }
  if (stage.status != "ok") {
    record["failure_stage"] = "repair_plan_failed";
    throw std::runtime_error("midplace repair failed: " + stage.status);
  }

  int64_t created = stage.created_count;
  if (hfn_created > 0) {
    // Count exact surviving newly created movable nodes against previous_names_
    // (ConeOpt/AreaRecovery inside run_repair_buffering_stage may unbuffer some
    // newly inserted W1 HFN buffers, so net surviving count != stage.created + hfn_created).
    int64_t net_new = 0;
    const int64_t nm_now = placedb_.num_movable_nodes();
    for (int64_t nid = 0; nid < nm_now; ++nid) {
      const auto& nm_str = placedb_.node_names[static_cast<size_t>(nid)];
      if (!previous_names_.count(nm_str) && nm_str.rfind("blockage", 0) != 0) {
        ++net_new;
      }
    }
    created = net_new;
  }
  const int64_t deleted = stage.deleted_count;
  const int64_t inserted = (hfn_created > 0) ? created : stage.inserted_count;
  const int64_t resized = stage.resized_count;
  const int64_t moved = stage.moved_count;
  const bool topo_mutated = (created > 0 || deleted > 0 || hfn_byp_wins > 0 || stage.abc_cones_committed > 0);
  const std::string mutation =
      (topo_mutated && resized > 0)
          ? (deleted > 0 ? "resize+topo" : "resize+insert")
          : (topo_mutated ? (created > 0 && deleted > 0 ? "insert+delete"
                             : (created > 0 ? "insert" : "delete"))
                          : (resized > 0 ? (moved > 0 ? "resize+move" : "resize-only")
                                         : (moved > 0 ? "move-only" : "noop")));
  record["mutation_kind"] = mutation;
  record["repair_inserted_count"] = inserted;
  record["repair_created_count"] = created;
  record["repair_deleted_count"] = deleted;
  record["repair_resized_count"] = resized;
  record["repair_moved_count"] = moved;
  record["post_counts"] = topology_counts_json(placedb_, rawdb_);
  record["post_topology_generation"] = placedb_.topology_generation;

  if (window_index) {
    Json entry = {
        {"window", *window_index},
        {"mode", repair_mode},
        {"mutation_kind", mutation},
        {"inserted_count", inserted},
        {"created_count", created},
        {"deleted_count", deleted},
        {"resized_count", resized},
        {"moved_count", moved},
        {"max_buffers", stage.resolved_max_buffers},
    };
    if (!record.contains("window_repairs") || !record["window_repairs"].is_array()) {
      record["window_repairs"] = Json::array();
    }
    record["window_repairs"].push_back(entry);
    if (placer.inflation_s5b1 && !placer.inflation_s5b1->summaries.empty()) {
      placer.inflation_s5b1->summaries.back()["buffering"] = entry;
      placer.inflation_s5b1->flush_summaries();
    }
  }

  active = true;
  objectives_pending_after_repair = false;
  cfg_.repair.midplace_objectives_pending = false;
  record["objectives_ready_after_repair"] = true;

  if (consume_inflation_window) {
    Json wsum = {
        {"stage", request.execution.cursor.stage},
        {"iteration", request.execution.cursor.raw_iteration + 1},
        {"mode", repair_mode},
        {"mutation_kind", mutation},
        {"inserted_count", inserted},
        {"resized_count", resized},
    };
    schedule.record_inflation_window(request.execution.cursor.stage,
                                     request.execution.cursor.raw_iteration + 1, &wsum,
                                     /*count_inflation=*/!config.resume_s5b1);
    if (placer.inflation_s5b1 && (mutation == "noop" || (mutation == "resize-only" && can_inplace && stage.size_only_inplace))) {
      placer.inflation_s5b1->schedule() = *schedule.timing_schedule;
      placer.inflation_s5b1->summaries = schedule.timing_summaries;
      placer.inflation_s5b1->flush_summaries();
    }
  }

  if (mutation == "noop") {
    record["status"] = "placement_continuing";
    record["runtime_reused"] = true;
    write();
    if (!config.continue_placement) {
      record["status"] = "handoff_completed";
      record["gate_status"] = "passed";
      write();
      return GpRunOutcome::kBoundedStop;
    }
    return GpRunOutcome::kCompleted;
  }

  if (mutation == "resize-only" && can_inplace && stage.size_only_inplace) {
    record["runtime_sizing_sync"] = sync_size_only_runtime(placer, model, stage);
    record["status"] = "placement_continuing";
    record["runtime_reused"] = true;
    record["post_counts"] = topology_counts_json(placedb_, rawdb_);
    write();
    if (!config.continue_placement) {
      record["status"] = "handoff_completed_without_continuation";
      record["gate_status"] = "pending";
      write();
      return GpRunOutcome::kBoundedStop;
    }
    return GpRunOutcome::kCompleted;
  }

  if (!config.continue_placement) {
    record["status"] = "handoff_completed_without_continuation";
    record["gate_status"] = "pending";
    write();
    return GpRunOutcome::kBoundedStop;
  }

  if (is_cone_opt_mode) {
    // Ensure RoutabilityController waits a full min_interval after warm-restart
    // so GP spreads the newly inserted/cloned/moved cells before the next window.
    schedule.last_inflation_step = schedule.gp_steps;
  }
  seed_ = committed_seed(placedb_, old_seed);
  placedb_.pending_continuation_seed = *seed_;
  placedb_.pending_warm_schedule_state = warm;
  placedb_.cooptimization_geometry = nullptr;
  resume_cursor = request.execution.cursor.after_step(
      model.Lgamma_iteration, model.Llambda_density_weight_iteration, model.Lsub_iteration);
  if (resume_cursor.stage == request.execution.cursor.stage) {
    resume_sub_iteration =
        (consume_inflation_window || cfg_.routability.routability_opt_flag)
            ? model.routability_Lsub_iteration
            : model.Lsub_iteration;
  } else {
    resume_sub_iteration.reset();
  }
  record["resume_cursor"] = resume_cursor.to_json();
  record["remaining_effective_steps"] =
      remaining_steps(cfg_.gp.stages, resume_cursor, resume_sub_iteration);
  record["continuation_policy"] = config.resume_policy;
  record["status"] = "placement_runtime_rebuild_pending";
  record["carrier_rebuild_mode"] = "full";
  restarted = true;
  runtime_pending = true;
  write();
  std::clog << "Midplace repair committed (" << repair_mode << "): " << mutation
            << " created=" << created << " deleted=" << deleted
            << " resized=" << resized << " moved=" << moved << "\n";
  return GpRunOutcome::kRestartRequired;
}

void MidplaceRepairSession::fail(const std::string& error_message) {
  record["status"] = "failed";
  record["gate_status"] = "failed";
  record["failure_stage"] = active ? "post_handoff_step_failed" : "trigger_failed";
  record["error"] = error_message;
  write();
}

Params::Json MidplaceRepairSession::placement_finished() {
  if (has_last_step_summary_) {
    Json final_step = {
        {"step", last_step_num_},
        {"raw_iteration", last_step_raw_iter_},
        {"post_step_overflow", last_step_overflow_},
        {"wall_ms", last_step_wall_ms_},
        {"timing_objective_enabled", last_step_timing_enabled_},
        {"routability_objective_enabled", last_step_routability_enabled_},
        {"fixed_positions_checked", cached_fixed_count_},
    };
    latest_step_ = std::move(final_step);
    has_latest_step_ = true;
    has_last_step_summary_ = false;
  }
  if (has_latest_step_) {
    auto& steps = record["steps"];
    if (steps.empty() || steps.back().value("step", int64_t{-1}) != latest_step_.value("step", int64_t{-2})) {
      steps.push_back(latest_step_);
    }
  }
  if (config.bounded_steps > 0) {
    record["status"] = "incomplete";
    record["gate_status"] = "incomplete";
    record["stop_reason"] = active ? "placement_ended_before_bounded_steps" : "overflow_threshold_not_reached";
  } else {
    record["status"] = "placement_completed";
    record["terminal_status"] = "global_placement_completed";
  }
  write();
  return record;
}

Params::Json MidplaceRepairSession::finish_terminal(const std::function<Params::Json()>& finalize) {
  record["terminal_status"] = "materialization_and_legalization_running";
  write();
  Json result;
  try {
    result = finalize();
    if (!result.is_object() || !result.contains("inflation_s5b1_terminal")
        || !result["inflation_s5b1_terminal"].is_object()) {
      throw std::runtime_error("midplace terminal finalize returned missing inflation_s5b1_terminal payload");
    }
    const auto terminal = result.at("inflation_s5b1_terminal");
    if (result.value("status", std::string()) != "ok" || !terminal.value("legal", false)) {
      throw std::runtime_error("midplace terminal materialization or legalization failed");
    }
    record["terminal_outputs"] = {
        {"final_def", terminal.value("final_def", "")},
        {"final_verilog", terminal.value("final_verilog", "")},
    };
  } catch (const std::exception& err) {
    record["terminal_status"] = "failed";
    fail(err.what());
    throw;
  }
  record["status"] = "full_flow_completed";
  record["terminal_status"] = "legalization_completed";
  record["legality_status"] = "passed";
  record["terminal_counts"] = topology_counts_json(placedb_, rawdb_);
  write();
  return result;
}

std::unique_ptr<MidplaceRepairSession> create_midplace_session(PlacementEngine& engine, bool sync_from_idb) {
  if (!engine.cfg.repair.repair_buffering_midplace_enable &&
      !engine.cfg.discrete.s5b1_cone_opt_enabled) return nullptr;
  return std::make_unique<MidplaceRepairSession>(engine, sync_from_idb);
}

}  // namespace ecc_placeopt::flows
