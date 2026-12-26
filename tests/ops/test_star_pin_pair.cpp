#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/flows/timing_placement.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/star_tdp/star_pin_pair.h>
#include <ecc_placeopt/ops/star_tdp/star_timing_adjoint.h>

#include <cmath>
#include <iostream>

namespace {
using namespace ecc_placeopt;
using namespace ecc_placeopt::ops;

void near(double got, double want, double tolerance = 1e-9) {
  TORCH_CHECK(std::abs(got - want) <= tolerance, "expected ", want, ", got ", got);
}

void check_rc(const torch::Device& device) {
  // Timing CSR rows are not in placement net order. Net 0 is arc-less,
  // net 1 contains the retained two-sink tree and net 2 exceeds the cap.
  StarPinPair pairs(torch::tensor({{0, 1}, {0, 2}, {3, 4}}, torch::kLong),
                   torch::tensor({0, 0, 2, 3}), torch::tensor({-1, 0, 3}),
                   torch::tensor({1, 1, 1, 0, 0}), torch::tensor({0, 4, 7}),
                   4, 2., 1., 2.);
  pairs.to(device);
  TORCH_CHECK(pairs.pair_count() == 2, "net degree filter ignored placement net order");
  const auto options = torch::TensorOptions().dtype(torch::kFloat64).device(device);
  const auto pos = torch::tensor({0., 2., 6., 3., 4., 0., 0., 0., 1., 1.}, options);
  const auto caps = torch::tensor({0., 0.1, 0.2, 0.3, 0.4}, options);
  const auto length = pairs.length(pos, StarDistance::L1, 1.);
  const auto rc = pairs.rc(length, {caps, caps * 2., caps * 3.});
  near(length[0].item<double>(), 1.);
  near(length[1].item<double>(), 3.);
  near(rc.loads[0][0].item<double>(), 4.3);
  near(rc.delays[0][1].item<double>(), 1.2);
  near(rc.delays[0][2].item<double>(), 10.2);
  near(rc.delays[1][2].item<double>(), 11.4);
  near(rc.impulses[0][2].item<double>(), 10.2 * 10.2);
  near(rc.delays[0][4].item<double>(), 0.);
  // Independently differentiate the load recurrence: driver's load sees a
  // full wire cap per pair, while the sink sees its half of that pair.
  const auto seed = torch::tensor({2., 3., 5., 0., 0.}, options);
  const auto load = pairs.load_adjoint(seed, {}, StarLoadGeometry::Pair);
  near(load[0].item<double>(), 3.5);
  near(load[1].item<double>(), 4.5);
  const auto scaled = pairs.load_adjoint(seed, torch::tensor({0.5}, options), StarLoadGeometry::Pair);
  near(scaled[1].item<double>(), 3.5);
  const auto net = pairs.load_adjoint(seed, {}, StarLoadGeometry::NetLogSumExp);
  near(net[0].item<double>(), 2.5);
  near(net[1].item<double>(), 3.5);
  auto [s_split, g_split] = pairs.load_adjoint_split(seed, torch::zeros_like(seed), StarLoadSign::Clamp);
  near(s_split[0].item<double>(), 1.5);
  near(s_split[1].item<double>(), 2.5);
  near(g_split[0].item<double>(), 2.0);

  const auto weights = torch::tensor({1.5, 0.8}, options);
  for (const auto geometry : {StarLoadGeometry::Pair, StarLoadGeometry::NetLogSumExp}) {
    const auto objective = [&](const torch::Tensor& p) {
      return pairs.objective(p, caps, weights, load, StarDistance::LogSumExp, geometry, 0.6);
    };
    // Nonzero components on both axes exercise the x/y packed gradient
    // and a common driver that collects two independent sink forces.
    auto probe = pos.clone();
    probe[6] = 0.3;
    probe[7] = -0.7;
    probe.requires_grad_(true);
    const auto g = torch::autograd::grad({objective(probe)}, {probe})[0];
    for (int i = 0; i < probe.numel(); ++i) {
      const auto delta = torch::zeros_like(probe);
      delta[i] = 1e-5;
      const auto fd = ((objective(probe.detach() + delta) - objective(probe.detach() - delta)) / 2e-5).item<double>();
      near(g[i].item<double>(), fd, 3e-7);
    }
    near(g.slice(0, 0, 5).sum().item<double>(), 0.);
    near(g.slice(0, 5, 10).sum().item<double>(), 0.);
    const auto rowsum = pairs.rowsum(probe.detach(), caps, weights, load, torch::arange(5, options.dtype(torch::kLong)),
        5, 2, StarDistance::LogSumExp, geometry, 0.6);
    TORCH_CHECK(rowsum[0].item<double>() > 0. && rowsum[1].item<double>() > 0.,
                "Star curvature must include the movable endpoints");
    near(rowsum[2].item<double>(), 0.);
    const auto lse_rowsum = pairs.rowsum(probe.detach(), caps, weights, load,
        torch::arange(5, options.dtype(torch::kLong)), 5, 2, StarDistance::LogSumExp,
        StarLoadGeometry::NetLogSumExp, 0.6);
    TORCH_CHECK(torch::isfinite(lse_rowsum).all().item<bool>() && lse_rowsum.sum().item<double>() > 0.,
                "net-LSE load curvature must contribute a finite MM diagonal");
  }
  const auto coincident = torch::zeros_like(pos).requires_grad_(true);
  const auto coincident_length = pairs.length(coincident, StarDistance::LogSumExp, 0.6).sum();
  near(coincident_length.item<double>(), 0.);
  near(torch::autograd::grad({coincident_length}, {coincident})[0].norm().item<double>(), 0.);
}

void check_external_pad_boundary() {
  MacroPlaceDB db;
  db.num_physical_nodes = 5;
  db.num_terminals = 1;
  db.num_terminal_NIs = 2;
  db.pin_names = {"package_io", "pad:PAD", "pad:Y", "cell:A", "cell2:Y", "package_out"};
  db.pin2node_map = {3, 2, 2, 0, 1, 4};
  db.pin2net_map = {0, 0, 1, 1, 2, 2};
  db.flat_net2pin_map = {0, 1, 2, 3, 4, 5};
  db.flat_net2pin_start_map = {0, 2, 4, 6};
  const auto excluded = db.external_pad_net_ids();
  TORCH_CHECK(excluded == std::vector<int32_t>{0}, "only the external PAD connection belongs in the Star exclusion");

  // The placement and timing nets use different order. The PAD can drive
  // in either direction, and the PAD's internal output still drives logic.
  StarPinPair pairs(torch::tensor({{2, 3}, {0, 1}, {1, 0}, {4, 5}}, torch::kLong),
                   torch::tensor({0, 1, 3, 4}), torch::tensor({2, 0, 4}),
                   torch::tensor(db.pin2net_map), torch::tensor(db.flat_net2pin_start_map),
                   100, 2., 1., 1., excluded);
  TORCH_CHECK(torch::equal(pairs.drivers, torch::tensor({2, 4}, torch::kLong))
                  && torch::equal(pairs.sinks, torch::tensor({3, 5}, torch::kLong)),
              "Star must retain both internal logic and ordinary top-level connections");
}

void check_filter_non_authoritative_timing_arcs() {
  // Net 0: normal driver=1 -> sinks 2, 3
  // Net 1: bidirectional INOUT with authoritative driver=10, plus stray arcs from source=11,
  //        self-loop (10 -> 10), and duplicate sink (10 -> 12).
  auto net2driver = torch::tensor({1, 10}, torch::kLong);
  auto arcs = torch::tensor({
      {1, 2},
      {1, 3},
      {10, 11},
      {10, 12},
      {11, 10},
      {11, 12},
      {10, 10},
      {10, 12},
  }, torch::kLong);
  auto starts = torch::tensor({0, 2, 8}, torch::kLong);
  auto [filtered_arcs, filtered_starts] = filter_non_authoritative_timing_arcs(net2driver, arcs, starts);
  TORCH_CHECK(torch::equal(filtered_starts, torch::tensor({0, 2, 4}, torch::kLong)),
              "filtered_starts mismatch");
  TORCH_CHECK(torch::equal(filtered_arcs, torch::tensor({{1, 2}, {1, 3}, {10, 11}, {10, 12}}, torch::kLong)),
              "filtered_arcs mismatch");
}

void check_config() {
  using Json = Params::Json;
  const auto default_cfg = parse_placeopt_config_json(Json::object(), false);
  TORCH_CHECK(default_cfg.timing.timing_placement_carrier == TimingCarrierMode::StarPinPair,
              "StarPinPair is the default timing_placement_carrier");
  TORCH_CHECK(!flows::diff_tdp_enabled(default_cfg),
              "Default config without with_sta must not enable diff_tdp or throw");
  const auto config = parse_placeopt_config_json(
      {{"timing_placement_carrier", "star_pin_pair"}, {"with_sta", 1}, {"enable_net_weighting", 1}}, false);
  TORCH_CHECK(flows::diff_tdp_enabled(config) && !flows::diff_tdp_uses_direct_loss(config)
      && !config.timing.enable_net_weighting && config.timing.star.distance == StarDistance::LogSumExp,
      "Star must select its own coordinate timing carrier");
  const auto window = parse_placeopt_config_json(
      {{"flow_kind", "placement"}, {"timing_placement_carrier", "star_pin_pair"}, {"timing_opt_enabled", 1}}, true);
  TORCH_CHECK(window.timing.timing_placement_carrier == TimingCarrierMode::StarPinPair
      && flows::diff_tdp_enabled(window) && !window.timing.enable_net_weighting,
      "Star selection must survive the all-on placement window defaults");
  const auto active = flows::freeze_diff_tdp_step_status(config, 1, torch::tensor(0.1), {}, true, false);
  TORCH_CHECK(active.topology_refresh_due && !flows::should_use_live_timing_loss(config, active),
      "the active Star gate should refresh without enabling direct loss");
  TORCH_CHECK(config.timing.star.surrogate_mode == StarSurrogateMode::CoalescedSteinerElmore
      && config.timing.star.load_geometry == StarLoadGeometry::CoalescedSteinerLse
      && config.timing.star.steiner_max_degree == 1000000
      && config.geometry.ignore_net_degree == 1000000.0
      && config.timing.star.lcb_ff_clock_enabled
      && config.timing.star.lcb_ff_clock_steiner_enabled
      && config.timing.star.refresh_mode == StarRefreshMode::Dynamic
      && config.timing.star.stiffness_bridge
      && !config.timing.star.recalibrate_on_restart
      && config.timing.star.history_reference_interval == 15.0
      && config.timing.star.macro_exclusion_enabled
      && config.timing.star.row_gap_blockages_enabled
      && config.timing.star.d_metric_legalize
      && config.timing.star.d_metric_legalize_max_weight == 64.0
      && config.timing.star.d_metric_legalize_anchor_boost == 0.5,
      "Star mainline defaults must be active");
  const auto custom = parse_placeopt_config_json(
      {{"timing_placement_carrier", "star_pin_pair"}, {"with_sta", 1},
       {"d_metric_legalize_flag", 0}, {"star_refresh_mode", "fixed"},
       {"star_load_geometry", "lse_net"}}, false);
  TORCH_CHECK(!custom.timing.star.d_metric_legalize
      && custom.timing.star.refresh_mode == StarRefreshMode::Fixed
      && custom.timing.star.load_geometry == StarLoadGeometry::NetLogSumExp,
      "Mainline Star options must parse cleanly");
  const auto legacy_template = parse_placeopt_config_json(
      {{"timing_placement_carrier", "star_pin_pair"}, {"with_sta", 1},
       {"star_restart_history_mode", "selective_sigmoid"},
       {"star_post_restart_max_kappa", 0.2},
       {"star_satisfied_release_mode", "off"},
       {"star_kappa_recalibrate_on_restart", 1},
       {"star_input_history_reference_interval", 0.0}}, false);
  TORCH_CHECK(!legacy_template.timing.star.recalibrate_on_restart
      && legacy_template.timing.star.history_reference_interval == 15.0,
      "Retired pre-S4 template overrides must normalize to S4 mainline defaults");
  const auto explicit_recal = parse_placeopt_config_json(
      {{"timing_placement_carrier", "star_pin_pair"}, {"with_sta", 1},
       {"star_kappa_recalibrate_on_restart", 1}}, false);
  TORCH_CHECK(explicit_recal.timing.star.recalibrate_on_restart,
      "Explicit star_kappa_recalibrate_on_restart on clean S4 JSON must still be honored");
}

void check_snapshot_temperature(const torch::Device& device) {
  const auto options = torch::TensorOptions().dtype(torch::kFloat64).device(device);
  auto star = std::make_shared<StarTimingAdjoint>(1., true);
  const auto index = torch::zeros({1}, options.dtype(torch::kLong));
  const auto evaluate = [&](double gap) {
    star->begin();
    auto a = torch::zeros({1}, options).requires_grad_(true);
    auto b = torch::full({1}, gap, options).requires_grad_(true);
    const auto zero = torch::zeros({1}, options);
    const auto merged = star->merge(0, index, {a, a, zero, zero}, {b, b, zero, zero});
    near(merged[0].item<double>(), gap + std::log1p(std::exp(-gap)));
    const auto grads = torch::autograd::grad({merged[0].sum()}, {a, b});
    near(grads[1].item<double>(), 1. / (1. + std::exp(-gap / star->tau())));
    near((grads[0] + grads[1]).item<double>(), 1.);
    star->finish();
  };
  evaluate(10.);
  near(star->tau(), 1.);
  evaluate(30.);
  near(star->tau(), 20. * 1.4826 / 1.70);
  evaluate(10.);
  star->clear_history();
  evaluate(100.);
  near(star->tau(), 20. * 1.4826 / 1.70);
}
void check_cuda_vs_cpu_parity() {
  // Build a multi-net circuit with varying fanouts (2..12 pins) and verify exact CPU-vs-CUDA parity
  // for fused objective, autograd pin gradients, and rowsum curvature across float32 & float64.
  constexpr int64_t kNets = 64;
  std::vector<int64_t> arcs_flat, starts{0}, drivers_vec, pin2net, pnet_starts{0};
  int64_t cur_pin = 0;
  for (int64_t n = 0; n < kNets; ++n) {
    const int64_t fanout = 1 + (n % 10);
    const int64_t drv = cur_pin++;
    drivers_vec.push_back(drv);
    pin2net.push_back(n);
    for (int64_t s = 0; s < fanout; ++s) {
      const int64_t snk = cur_pin++;
      pin2net.push_back(n);
      arcs_flat.push_back(drv);
      arcs_flat.push_back(snk);
    }
    starts.push_back(static_cast<int64_t>(arcs_flat.size() / 2));
    pnet_starts.push_back(cur_pin);
  }
  const int64_t num_pins = cur_pin;
  const int64_t num_nodes = num_pins / 2 + 4;
  const int64_t num_movable = num_nodes - 4;
  auto arcs = torch::tensor(arcs_flat, torch::kLong).view({-1, 2});
  auto t_starts = torch::tensor(starts, torch::kLong);
  auto t_drivers = torch::tensor(drivers_vec, torch::kLong);
  auto t_pin2net = torch::tensor(pin2net, torch::kLong);
  auto t_pstarts = torch::tensor(pnet_starts, torch::kLong);

  StarPinPair cpu_pairs(arcs, t_starts, t_drivers, t_pin2net, t_pstarts, 100, 1.05, 1.1e-4, 2.0);
  StarPinPair cuda_pairs(arcs, t_starts, t_drivers, t_pin2net, t_pstarts, 100, 1.05, 1.1e-4, 2.0);
  cuda_pairs.to(torch::kCUDA);

  torch::manual_seed(42);
  auto pos_cpu_f64 = torch::rand({2 * num_pins}, torch::kFloat64) * 500.0;
  auto caps_cpu_f64 = torch::rand({num_pins}, torch::kFloat64) * 0.05;
  auto dw_cpu_f64 = torch::rand({cpu_pairs.pair_count()}, torch::kFloat64) * 3.0;
  auto lw_cpu_f64 = (torch::rand({cpu_pairs.pair_count()}, torch::kFloat64) - 0.2) * 2.0;
  auto p2n_cpu = torch::randint(0, num_nodes, {num_pins}, torch::kLong);
  auto p2n_cuda = p2n_cpu.to(torch::kCUDA);

  for (auto dtype : {torch::kFloat64, torch::kFloat32}) {
    const double tol = (dtype == torch::kFloat64) ? 1e-9 : 1e-4;
    auto pos_cpu = pos_cpu_f64.to(dtype);
    auto caps_cpu = caps_cpu_f64.to(dtype);
    auto dw_cpu = dw_cpu_f64.to(dtype);
    auto lw_cpu = lw_cpu_f64.to(dtype);
    auto pos_cuda = pos_cpu.to(torch::kCUDA);
    auto caps_cuda = caps_cpu.to(torch::kCUDA);
    auto dw_cuda = dw_cpu.to(torch::kCUDA);
    auto lw_cuda = lw_cpu.to(torch::kCUDA);

    for (auto dist : {StarDistance::L1, StarDistance::WeightedAverage, StarDistance::LogSumExp}) {
      for (auto geom : {StarLoadGeometry::Pair, StarLoadGeometry::NetLogSumExp}) {
        auto p_c = pos_cpu.clone().requires_grad_(true);
        auto p_g = pos_cuda.clone().requires_grad_(true);
        auto obj_c = cpu_pairs.objective(p_c, caps_cpu, dw_cpu, lw_cpu, dist, geom, 8.0);
        auto obj_g = cuda_pairs.objective(p_g, caps_cuda, dw_cuda, lw_cuda, dist, geom, 8.0);
        auto grad_c = torch::autograd::grad({obj_c}, {p_c})[0];
        auto grad_g = torch::autograd::grad({obj_g}, {p_g})[0].cpu();
        const double obj_rel = std::abs(obj_c.item<double>() - obj_g.item<double>())
            / std::max(1.0, std::abs(obj_c.item<double>()));
        TORCH_CHECK(obj_rel <= tol, "StarPinPair CUDA-vs-CPU objective mismatch: rel=", obj_rel);
        const double grad_diff = (grad_c - grad_g).abs().max().item<double>();
        const double grad_scale = std::max(1.0, grad_c.abs().max().item<double>());
        TORCH_CHECK(grad_diff / grad_scale <= tol, "StarPinPair CUDA-vs-CPU grad mismatch: ", grad_diff / grad_scale);

        auto rs_c = cpu_pairs.rowsum(pos_cpu, caps_cpu, dw_cpu, lw_cpu, p2n_cpu, num_nodes, num_movable, dist, geom, 8.0);
        auto rs_g = cuda_pairs.rowsum(pos_cuda, caps_cuda, dw_cuda, lw_cuda, p2n_cuda, num_nodes, num_movable, dist, geom, 8.0).cpu();
        const double rs_diff = (rs_c - rs_g).abs().max().item<double>();
        const double rs_scale = std::max(1.0, rs_c.abs().max().item<double>());
        TORCH_CHECK(rs_diff / rs_scale <= tol, "StarPinPair CUDA-vs-CPU rowsum mismatch: ", rs_diff / rs_scale);
      }
    }
  }
}
}

int main(int argc, char**) {
  try {
    if (argc > 1 && !torch::cuda::is_available()) return 77;
    torch::set_num_threads(2);
    const auto device = argc > 1 ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
    check_rc(device);
    check_external_pad_boundary();
    check_filter_non_authoritative_timing_arcs();
    check_snapshot_temperature(device);
    check_config();
    if (argc > 1) check_cuda_vs_cpu_parity();
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
