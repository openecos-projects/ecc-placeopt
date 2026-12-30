#include <ecc_placeopt/runtime_profile.h>
// flows/gr_sizing.py: immutable initial routing and optional final reroute.
#include <ecc_placeopt/flows/gr_sizing.h>
#include <ecc_placeopt/flows/diff_sizing.h>
#include <ecc_placeopt/ops/gpugr/gpugr.h>
#include <ecc_placeopt/placer.h>
#include <ecc_placeopt/resource_paths.h>
#include <ecc_placeopt/sha256.h>
#include <ecc_placeopt/timing_model.h>
#include <zlib.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <unordered_map>

namespace ecc_placeopt::flows {
namespace {
using Json = Params::Json;
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }
void write_json(const std::filesystem::path& path, const Json& payload) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out << payload.dump(2) << '\n';
}

std::vector<std::string> collect_excluded_clock_net_names(const MacroPlaceDB& placedb) {
  std::vector<std::string> names = placedb.clock_net_names;
  auto append_unique = [&](const std::string& name) {
    if (!name.empty() && std::find(names.begin(), names.end(), name) == names.end()) {
      names.push_back(name);
    }
  };
  if (placedb.timing) {
    for (const auto& name : placedb.timing->clock_source_net_names) append_unique(name);
    std::set<int32_t> clock_nets;
    for (auto pin : placedb.timing->clock_pins.data) {
      if (pin >= 0 && static_cast<size_t>(pin) < placedb.pin2net_map.size()) {
        clock_nets.insert(placedb.pin2net_map.at(pin));
      }
    }
    for (auto net : clock_nets) {
      if (net >= 0 && static_cast<size_t>(net) < placedb.net_names.size()) {
        append_unique(placedb.net_names.at(net));
      }
    }
  }
  return names;
}

ops::GRPinMapping build_signal_pin_mapping(const MacroPlaceDB& placedb,
                                           const std::vector<std::string>& excluded_clock_names) {
  ops::GRPinMapping mapping;
  for (size_t i = 0; i < placedb.pin_names.size(); ++i) {
    if (!mapping.pin_names.emplace(placedb.pin_names[i], i).second) {
      throw std::runtime_error("GR timing requires unique physical pin names");
    }
  }
  for (size_t i = 0; i < placedb.net_names.size(); ++i) {
    if (!mapping.net_names.emplace(placedb.net_names[i], i).second) {
      throw std::runtime_error("GR timing requires unique physical net names");
    }
  }
  mapping.pin_net = placedb.pin2net_map;
  if (placedb.timing) mapping.driver_pin = placedb.timing->net2driver_pin_map.data;
  mapping.eligible_nets.assign(placedb.num_nets(), 1);
  // Use the same authoritative clock exclusion set for routing and RC packing.
  for (const auto& name : excluded_clock_names) {
    if (mapping.net_names.count(name)) mapping.eligible_nets.at(mapping.net_names.at(name)) = 0;
  }
  return mapping;
}

std::string compute_placedb_geometry_sha256(const MacroPlaceDB& placedb) {
  Sha256 geometry;
  for (const auto* values : {&placedb.node_x, &placedb.node_y, &placedb.node_size_x, &placedb.node_size_y,
                             &placedb.pin_offset_x, &placedb.pin_offset_y}) {
    geometry.update(values->data(), values->size() * sizeof(float));
  }
  if (placedb.timing) {
    const auto& offsets = placedb.timing->inst_libcell_offset.data;
    geometry.update(offsets.data(), offsets.size() * sizeof(int32_t));
  }
  for (size_t i = 0; i < placedb.node_names.size(); ++i) {
    if (i) geometry.update("\n");
    geometry.update(placedb.node_names[i]);
  }
  return geometry.digest();
}

void prepare_gr_sizing_impl(PlaceOptConfig& cfg, MacroPlaceDB& placedb,
                            std::shared_ptr<ops::XplaceParserCache> router_cache);

}  // namespace

std::string resolve_spef_input(const PlaceOptConfig& cfg) {
  if (!cfg.io.spef_input.empty()) return cfg.io.spef_input;
  return cfg.io.design_inputs.spef_path;
}

std::vector<std::string> exclude_bidirectional_port_nets(
    const MacroPlaceDB& placedb, ops::GRPinMapping& mapping) {
  std::vector<std::string> excluded_names;
  for (int32_t nid : placedb.bidirectional_port_net_ids()) {
    if (nid < 0 || static_cast<size_t>(nid) >= mapping.eligible_nets.size()) continue;
    mapping.eligible_nets[nid] = 0;
    if (static_cast<size_t>(nid) < placedb.net_names.size()) {
      excluded_names.push_back(placedb.net_names[nid]);
    }
  }
  std::sort(excluded_names.begin(), excluded_names.end());
  excluded_names.erase(std::unique(excluded_names.begin(), excluded_names.end()),
                       excluded_names.end());
  return excluded_names;
}

std::vector<std::string> exclude_bidirectional_inout_driver_conflicts(
    const ops::XplaceTimingRoutePack& pack, ops::GRPinMapping& mapping) {
  // Exclude eligible nets where a top-level bidirectional IO port conflicts
  // with an internal physical driver: PlaceDB may mark the top-level INOUT
  // port as the net driver while native GR marks the internal cell output as
  // pin_is_driver=1. Leave those nets on fallback RC instead of aborting GR
  // tree packing.
  std::vector<std::string> excluded_names;
  if (pack.pin_is_driver.empty() || pack.pin_net.empty() || pack.pin_names.empty() ||
      pack.net_names.empty() || mapping.driver_pin.empty() || mapping.eligible_nets.empty()) {
    return excluded_names;
  }
  std::unordered_map<int32_t, std::string> py_pin_id_to_name;
  bool built_pin_lookup = false;
  const size_t num_route_pins = std::min({pack.pin_is_driver.size(), pack.pin_net.size(),
                                          pack.pin_names.size()});
  for (size_t route_pin_idx = 0; route_pin_idx < num_route_pins; ++route_pin_idx) {
    if (pack.pin_is_driver[route_pin_idx] == 0) continue;
    const int32_t route_net_idx = pack.pin_net[route_pin_idx];
    if (route_net_idx < 0 || static_cast<size_t>(route_net_idx) >= pack.net_names.size()) {
      continue;
    }
    const std::string& net_name = pack.net_names[route_net_idx];
    const auto net_it = mapping.net_names.find(net_name);
    if (net_it == mapping.net_names.end()) continue;
    const int32_t py_net_id = net_it->second;
    if (py_net_id < 0 || static_cast<size_t>(py_net_id) >= mapping.eligible_nets.size() ||
        mapping.eligible_nets[py_net_id] == 0 ||
        static_cast<size_t>(py_net_id) >= mapping.driver_pin.size()) {
      continue;
    }
    const int32_t py_drv_pin = mapping.driver_pin[py_net_id];
    if (py_drv_pin < 0) continue;
    const std::string& native_drv_name = pack.pin_names[route_pin_idx];
    const auto pin_it = mapping.pin_names.find(native_drv_name);
    if (pin_it != mapping.pin_names.end() && pin_it->second == py_drv_pin) {
      continue;
    }
    if (!built_pin_lookup) {
      py_pin_id_to_name.reserve(mapping.pin_names.size());
      for (const auto& [pname, pid] : mapping.pin_names) {
        py_pin_id_to_name.emplace(pid, pname);
      }
      built_pin_lookup = true;
    }
    const auto drv_name_it = py_pin_id_to_name.find(py_drv_pin);
    const std::string py_drv_name =
        (drv_name_it != py_pin_id_to_name.end()) ? drv_name_it->second : std::string();
    if (native_drv_name.find(':') == std::string::npos ||
        py_drv_name.find(':') == std::string::npos) {
      mapping.eligible_nets[py_net_id] = 0;
      excluded_names.push_back(net_name);
    }
  }
  return excluded_names;
}

void prepare_spef_sizing(const PlaceOptConfig& cfg, MacroPlaceDB& placedb) {
  ECC_PLACEOPT_PROFILE_SCOPE("spef.prepare");
  const auto start = Clock::now();
  const std::string spef_raw = resolve_spef_input(cfg);
  if (spef_raw.empty()) throw std::invalid_argument("timing_rc_mode=spef requires spef_input");
  const std::filesystem::path spef_path(spef_raw);
  if (!std::filesystem::is_regular_file(spef_path)) {
    throw std::runtime_error("SPEF file does not exist: " + spef_path.string());
  }
  const double coupling_cap_scale = cfg.timing.spef_coupling_cap_scale;
  const bool reconcile_lumped_cap = cfg.timing.spef_reconcile_lumped_cap;
  const auto excluded_clocks = collect_excluded_clock_net_names(placedb);
  auto mapping = build_signal_pin_mapping(placedb, excluded_clocks);
  const auto bidirectional_port_nets = exclude_bidirectional_port_nets(placedb, mapping);
  const std::string geometry_digest = compute_placedb_geometry_sha256(placedb);
  auto op = std::make_shared<ops::GRParasitics>(
      ops::prepare_spef_snapshot(spef_path.string(), mapping, coupling_cap_scale, reconcile_lumped_cap));
  const auto& tree = op->snapshot;
  Json report = tree.model_report;
  report.update({{"timing_rc_mode", "spef"}, {"spef_input", spef_path.string()},
                 {"input_sha256", sha256_file(spef_path.string())}, {"geometry_sha256", geometry_digest},
                 {"router_calls", 0}, {"prepare_seconds", seconds(start)},
                 {"vertices", tree.parent.numel()}, {"edges", tree.edge_parent.numel()},
                 {"covered_pins", tree.valid_pin_ids.numel()}, {"eligible_nets", tree.net_ids.numel()},
                 {"filtered_nets", tree.filtered_net_count},
                 {"bidirectional_port_nets", bidirectional_port_nets},
                 {"filtered_bidirectional_port_net_count", bidirectional_port_nets.size()},
                 {"wire_cap_pf", tree.wire_cap.sum().item<double>()},
                 {"threads", cfg.device.num_threads}});
  const auto output = std::filesystem::path(cfg.io.result_dir) / "spef_parasitics";
  write_json(output / "snapshot.json", report);
  placedb.gr_sizing = std::make_shared<GRSizingSession>(
      GRSizingSession{std::move(op), std::move(report), std::move(mapping.pin_names)});
}

namespace {
void prepare_gr_sizing_impl(PlaceOptConfig& cfg, MacroPlaceDB& placedb,
                            std::shared_ptr<ops::XplaceParserCache> router_cache) {
  ECC_PLACEOPT_PROFILE_SCOPE("gr.prepare_route");
  const auto start = Clock::now();
  ops::XplaceRouteRequest request;
  if (cfg.io.lef_input.empty()) {
    if (!cfg.io.design_inputs.tech_lef_path.empty()) {
      cfg.io.lef_input.push_back(cfg.io.design_inputs.tech_lef_path);
    }
    for (const auto& lef : cfg.io.design_inputs.lef_paths) {
      cfg.io.lef_input.push_back(lef.string());
    }
  }
  request.lefs = cfg.io.lef_input;
  const auto original_def = cfg.io.def_input;
  request.threads = cfg.device.num_threads;
  const auto [x, y] = ops::compute_route_grid_like_xplace(cfg, placedb);
  request.route_xsize = x; request.route_ysize = y;
  request.rrr_iters = cfg.timing.gr_sizing_rrr_iters;
  request.backend = cfg.routability.gpugr_backend == GpuGrBackend::Auto
                        ? std::string("cpu_pr_mt")
                        : std::string(to_string(cfg.routability.gpugr_backend));
  request.bottom_routing_layer = cfg.routability.gpugr_bottom_routing_layer;
  request.top_routing_layer = cfg.routability.gpugr_top_routing_layer;
  request.clock_net_names = collect_excluded_clock_net_names(placedb);
  const auto xplace_lut_dir = xplace_flute_lut_dir();
  request.powv_path = (xplace_lut_dir / "POWV9.dat").string();
  request.post_path = (xplace_lut_dir / "POST9.dat").string();
  request.include_timing_route_pack = true;

  bool cache_hit = false;
  ops::XplaceRouteResult routed;
  if (ops::has_active_idb_design()) {
    if (!router_cache) router_cache = std::make_shared<ops::XplaceParserCache>();
    cache_hit = router_cache->has_cached_state();
    routed = router_cache->sync_from_idb_and_route(request);
  } else {
    request.def_path = original_def;
    if (std::filesystem::path(original_def).extension() == ".gz") {
      const auto materialized = std::filesystem::path(cfg.io.result_dir) / "gr_parasitics/input.def";
      std::filesystem::create_directories(materialized.parent_path());
      gzFile input = gzopen(original_def.c_str(), "rb");
      if (!input) throw std::runtime_error("Cannot decompress GR input DEF: " + original_def);
      struct Close { gzFile file; ~Close() { gzclose(file); } } close{input};
      std::ofstream out(materialized, std::ios::binary);
      out.exceptions(std::ios::failbit | std::ios::badbit);
      std::array<char, 65536> buffer;
      int count;
      while ((count = gzread(input, buffer.data(), buffer.size())) > 0) out.write(buffer.data(), count);
      if (count < 0) throw std::runtime_error("Corrupt compressed GR input DEF: " + original_def);
      request.def_path = materialized.string();
    }
    routed = ops::run_xplace_gpugr(request);
  }

  const double routing_seconds = seconds(start);
  const auto& pack = *routed.timing_route_pack;
  auto mapping = build_signal_pin_mapping(placedb, request.clock_net_names);
  const auto bidirectional_port_nets = exclude_bidirectional_port_nets(placedb, mapping);
  if (!bidirectional_port_nets.empty()) {
    std::clog << "GR sizing excluded " << bidirectional_port_nets.size()
              << " bidirectional port net(s) to fallback RC\n";
  }
  const auto excluded_inout_nets = exclude_bidirectional_inout_driver_conflicts(pack, mapping);
  if (!excluded_inout_nets.empty()) {
    std::clog << "GR sizing excluded " << excluded_inout_nets.size()
              << " bidirectional IO driver-conflict net(s) to fallback RC:";
    for (size_t i = 0; i < std::min<size_t>(excluded_inout_nets.size(), 8u); ++i) {
      std::clog << (i == 0 ? " " : ", ") << excluded_inout_nets[i];
    }
    std::clog << "\n";
  }
  const std::string geometry_digest = compute_placedb_geometry_sha256(placedb);
  const std::string input_sha256 = std::filesystem::is_regular_file(original_def)
                                       ? sha256_file(original_def)
                                       : geometry_digest;
  auto rc = ops::GRRCParameters::from_lefs(request.lefs, pack.layer_names);
  auto op = std::make_shared<ops::GRParasitics>(ops::prepare_gr_snapshot(pack, rc, mapping));
  const auto& tree = op->snapshot;
  Json report = tree.model_report;
  report.update({{"timing_rc_mode", "gr"}, {"native_pin_access_model", pack.pin_access_model},
                 {"via_cap_model", "omitted"}, {"rc_sources", rc.sources},
                 {"input_sha256", input_sha256}, {"geometry_sha256", geometry_digest},
                 {"router_calls", 1}, {"routing_seconds", routing_seconds}, {"prepare_seconds", seconds(start)},
                 {"native_route_stats", routed.native_route_stats},
                 {"vertices", tree.parent.numel()}, {"edges", tree.edge_parent.numel()},
                 {"covered_pins", tree.valid_pin_ids.numel()}, {"eligible_nets", tree.net_ids.numel()},
                 {"filtered_nets", tree.filtered_net_count},
                 {"bidirectional_port_nets", bidirectional_port_nets},
                 {"filtered_bidirectional_port_net_count", bidirectional_port_nets.size()},
                 {"filtered_inout_driver_conflict_net_count", excluded_inout_nets.size()},
                 {"wire_cap_pf", tree.wire_cap.sum().item<double>()},
                 {"parser_cache_hit", cache_hit}, {"threads", request.threads}, {"backend", request.backend}});
  const auto output = std::filesystem::path(cfg.io.result_dir) / "gr_parasitics";
  write_json(output / "snapshot.json", report);
  write_json(output / "clock_sources.json", {{"source", "ecc_sta_database"},
             {"clock_source_net_names", placedb.timing->clock_source_net_names},
             {"excluded_clock_net_names", request.clock_net_names}});
  placedb.gr_sizing = std::make_shared<GRSizingSession>(
      GRSizingSession{std::move(op), std::move(report), std::move(mapping.pin_names), std::move(router_cache)});
}
}  // namespace

void prepare_gr_sizing(PlaceOptConfig& cfg, MacroPlaceDB& placedb) {
  prepare_gr_sizing_impl(cfg, placedb, nullptr);
}

std::shared_ptr<GRSizingSession> remap_gr_sizing_session(const GRSizingSession& session, const MacroPlaceDB& placedb) {
  if (!session.op) {
    throw std::runtime_error("Cannot remap GR sizing session without an active GRParasitics operator");
  }
  std::vector<int64_t> order;
  order.reserve(placedb.pin_names.size());
  std::map<std::string, int32_t> pin_names;
  for (size_t i = 0; i < placedb.pin_names.size(); ++i) {
    const auto& pin = placedb.pin_names[i];
    const auto it = session.pin_names.find(pin);
    if (it == session.pin_names.end()) {
      throw std::out_of_range("GR sizing session missing pin during terminal remap: " + pin);
    }
    order.push_back(it->second);
    if (!pin_names.emplace(pin, static_cast<int32_t>(i)).second) {
      throw std::runtime_error("GR timing requires unique physical pin names");
    }
  }
  auto order_tensor = torch::tensor(order, torch::kInt64);
  auto frozen_op = std::make_shared<ops::GRParasitics>(session.op->snapshot.remap_pins(order_tensor));
  Json report = session.report;
  report["router_calls"] = 0;
  report["reused_optimization_lane_route"] = true;
  return std::make_shared<GRSizingSession>(
      GRSizingSession{std::move(frozen_op), std::move(report), std::move(pin_names), session.router_cache});
}

Params::Json finalize_gr_sizing(PlacementEngine& engine, Params::Json result) {
  ECC_PLACEOPT_PROFILE_SCOPE("terminal.gr_sta");
  if (result.value("status", std::string()) != "ok") return result;
  const auto session = engine.placedb.gr_sizing;
  if (!session || !session->op) {
    throw std::runtime_error("finalize_gr_sizing requires an active optimization-lane GR session");
  }
  const auto output = std::filesystem::path(engine.cfg.io.result_dir) / "gr_parasitics";
  const auto final_def = output / "final.def", final_v = output / "final.v";
  engine.write_back(final_def); engine.write_verilog(final_v);
  PlaceOptConfig terminal = engine.cfg;
  terminal.gp.flow_kind = flows::FlowKind::STA;
  terminal.gp.global_place_flag = false;
  terminal.gp.legalize_flag = false;
  terminal.gp.detailed_place_flag = false;
  terminal.gp.detailed_place_engine.clear();
  terminal.gp.gp_noise_ratio = 0.0;
  terminal.geometry.enable_fillers = false;
  terminal.geometry.random_center_init_flag = false;
  terminal.timing.with_sta = true;
  terminal.timing.timing_eval_flag = true;
  terminal.timing.differentiable_timing_obj = false;
  terminal.timing.diff_timing_driven_placement = false;
  terminal.discrete.timing_action_gradient_mode = ActionGradientMode::Off;
  terminal.discrete.placement_sizing_mode = PlacementSizingMode::PlaceOnly;
  terminal.discrete.sizing_parameterization = SizingParameterization::Logits;
  terminal.discrete.real_size_execution_mode = "continuous_only";
  terminal.discrete.real_size_warmup_steps = 0;
  terminal.io.def_input = final_def.string();
  terminal.io.verilog_input = final_v.string();
  terminal.io.result_dir = (output / "terminal_sta").string();
  if (terminal.routability.gpugr_backend == GpuGrBackend::Auto) {
    terminal.routability.gpugr_backend = GpuGrBackend::CpuPrMt;
  }
  // Reuse the optimization-lane frozen GR snapshot remapped onto the refreshed
  // PlaceDB pin order instead of launching a redundant second full GPUGR route.
  refresh_from_ecc_backend(engine, result.at("diff_sizing").at("refresh").at("backend_capabilities")
                                     .value("supports_apply_sizing", false));
  const auto terminal_session = remap_gr_sizing_session(*session, engine.placedb);
  engine.placedb.gr_sizing = terminal_session;
  engine.timing_model = std::make_unique<TimingModel>(terminal, engine.placedb);
  auto& terminal_model = *engine.timing_model;
  auto timing = terminal_model.evaluate_sta_record(engine.placedb);
  auto& elmore = *terminal_model.op_collections.elmore_delay_op;
  Json frozen_timing;
  {
    struct RestoreGR {
      ops::RCTiming& op;
      std::shared_ptr<ops::GRParasitics> provider;
      ops::RCModes loads, delays, ldelays, betas, impulses;
      ~RestoreGR() {
        op.frozen_gr = provider;
        op.loads = loads; op.delays = delays; op.ldelays = ldelays;
        op.betas = betas; op.impulses = impulses;
      }
    } restore{elmore, elmore.frozen_gr, elmore.loads, elmore.delays, elmore.ldelays, elmore.betas, elmore.impulses};
    elmore.frozen_gr = terminal_session->op;
    torch::NoGradGuard guard;
    auto metrics = terminal_model.model->timing_obj(terminal_model.pos, std::string("lut_only"));
    auto& timing_op = *terminal_model.op_collections.timing_propagation_op;
    frozen_timing = {{"wns", metrics.wns.item<double>()}, {"tns", metrics.tns.item<double>()},
                    {"slew_violation", timing_op.last_total_slew_violation.value()}, {"cap_violation", timing_op.last_total_cap_violation.value()},
                    {"master_state", "fresh_native_final"}};
  }
  Json report = {{"status", "ok"}, {"initial_snapshot", session->report}, {"terminal_snapshot", terminal_session->report},
                 {"router_calls", 1}, {"optimization_rc_calls", session->op->forward_calls},
                 {"optimization_rc_seconds", session->op->forward_seconds}, {"terminal_timing", timing},
                 {"frozen_snapshot_lut_timing", frozen_timing}, {"def", final_def.string()}, {"verilog", final_v.string()},
                 {"def_sha256", sha256_file(final_def.string())}, {"verilog_sha256", sha256_file(final_v.string())},
                 {"backend_caps", result.at("diff_sizing").at("refresh").at("backend_capabilities")}};
  write_json(output / "sizing.json", report);
  result["gr_sizing"] = std::move(report);
  result["gr_sizing_artifact"] = (output / "sizing.json").string();
  return result;
}
}  // namespace ecc_placeopt::flows
