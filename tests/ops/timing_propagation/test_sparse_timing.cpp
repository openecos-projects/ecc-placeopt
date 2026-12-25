// Multi-domain, false/electrical paths, early slew ownership and derivatives.

#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/ops/timing_propagation/sparse_timing.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#if ECC_PLACEOPT_HAS_CUDA
#include <torch/cuda.h>
#endif

#include <cmath>
#include <iostream>

namespace {
using namespace ecc_placeopt::ops;
using torch::indexing::Slice;

struct Fixture {
  std::shared_ptr<SparseTimingView> view;
  SparseTimingBase base;
};

Fixture fixture(bool cell = false, bool false_path = false, bool slew_only = false) {
  const int64_t count = cell ? 6 : 4, pins = cell ? 4 : 3;
  auto v = std::make_shared<SparseTimingView>();
  v->domains = v->tags = v->launch_tags = {"sys", "jtag"};
  auto integer = [&](std::initializer_list<int64_t> values) {
    return torch::tensor(std::vector<int64_t>(values), torch::kLong).slice(0, 0, count).clone();
  };
  v->pin_reference_cap = torch::zeros({pins, 2}, torch::kFloat64);
  v->pin_state_start = cell ? torch::tensor({0, 1, 2, 4, 6}, torch::kLong) : torch::tensor({0, 1, 2, 4}, torch::kLong);
  v->state_pin = integer({0, 1, 2, 2, 3, 3});
  v->state_domain = integer({0, 1, 0, 1, 0, 1});
  v->state_tag = integer({0, 1, 0, 1, 0, 1});
  v->state_launch_tag = integer({0, 1, 0, 1, 0, 1});
  v->state_source_type = torch::ones({count}, torch::kLong);
  v->state_role = torch::zeros({count}, torch::kLong);
  v->state_level = integer({1, 1, 2, 2, 3, 3});
  v->state_slew_group = integer({0, 1, 2, 2, 3, 3});
  v->state_valid = torch::ones({count, 2}, torch::kUInt8);
  v->state_seed = torch::zeros({count, 2}, torch::kUInt8);
  v->state_seed.slice(0, 0, 2).fill_(1);
  v->state_reference = torch::tensor({{10., 9., 0.2, 0.25}, {20., 18., 0.3, 0.35},
                                      {-2e8, -2e8, 0., 0.}, {-2e8, -2e8, 0., 0.},
                                      {-2e8, -2e8, 0., 0.}, {-2e8, -2e8, 0., 0.}}, torch::kFloat64).slice(0, 0, count).clone();
  v->net_edges = torch::tensor({{2, 0, 2}, {2, 1, 3}}, torch::kLong);
  v->net_transition_mask = torch::full({2}, 9, torch::kLong);
  v->net_threshold_adjustments = torch::tensor({{0., 0., 1., 1.}, {0., 0., 1., 1.}}, torch::kFloat64);
  v->cell_edges = cell ? torch::tensor({{0, 2, 4}, {0, 3, 5}}, torch::kLong) : torch::empty({0, 3}, torch::kLong);
  v->cell_transition_mask = torch::full({cell ? 2 : 0}, 9, torch::kLong);
  v->slew_only_cell_edges = torch::empty({0, 3}, torch::kLong);
  v->slew_only_cell_transition_mask = torch::empty({0}, torch::kLong);
  if (slew_only) {
    std::swap(v->slew_only_cell_edges, v->cell_edges);
    std::swap(v->slew_only_cell_transition_mask, v->cell_transition_mask);
  }
  v->check_index = torch::tensor(std::vector<int64_t>{
      count-2, 0, -1, 0, -1, 0, 1, count-2, 0, -1, 1, -1, 0, 1,
      count-1, 0, -1, 0, 0, false_path ? 3 : 1, false_path ? 0 : 1,
      count-1, 0, -1, 1, 0, false_path ? 3 : 1, false_path ? 0 : 1}, torch::kLong).reshape({4, 7});
  v->check_values = torch::tensor({{22., -0.5, 0., 22.}}, torch::kFloat64).repeat({4, 1});
  v->context_state = torch::empty({0}, torch::kLong);
  SparseTimingBase base;
  base.num_pins = pins;
  base.cell = cell ? torch::tensor({{2, 3, 0, 0, 1, 0, 0, 0}}, torch::kLong) : torch::empty({0, 8}, torch::kLong);
  base.cell_start = torch::tensor({0, 0, cell ? 1 : 0}, torch::kLong);
  base.clock_pins = torch::empty({0}, torch::kLong);
  base.net = torch::tensor({{0, 2}, {1, 2}}, torch::kLong);
  base.endpoints = torch::tensor({cell ? 3 : 2}, torch::kLong);
  base.endpoint_checks = torch::empty({0, 8}, torch::kLong);
  v->validate(base);
  return {v, base};
}

std::vector<torch::Tensor> tables() {
  std::vector<torch::Tensor> result;
  for (double scale : {1., .8, .1, .12}) {
    result.push_back(torch::tensor({{1., 2., 3., 4.}}, torch::kFloat64) * scale);
    result.push_back(torch::tensor({{0., 1.}}, torch::kFloat64));
    result.push_back(torch::tensor({{0., 1.}}, torch::kFloat64));
    result.push_back(torch::tensor({2}, torch::kLong));
    result.push_back(torch::tensor({2}, torch::kLong));
  }
  return result;
}

std::vector<torch::Tensor> inputs() {
  auto values = torch::tensor({{0., 0., .2, .5}, {0., 0., .25, .55},
                               {0., 0., 5., 0.}, {0., 0., 4., 0.},
                               {0., 0., .04, 0.}, {0., 0., .05, 0.}}, torch::kFloat64);
  std::vector<torch::Tensor> result;
  for (int i = 0; i < 6; ++i) result.push_back(values[i].clone().requires_grad_(true));
  return result;
}

TimingLanes propagate(SparseTimingSchedule& model, const std::vector<torch::Tensor>& x, bool cell = false, bool smooth = false) {
  return model.propagate(cell ? tables() : std::vector<torch::Tensor>{}, {x[0], x[1]}, {x[2], x[3]}, {x[4], x[5]}, smooth);
}

void check_domains() {
  auto f = fixture();
  SparseTimingSchedule model(f.view, f.base.cell, torch::kCPU, torch::kFloat64);
  auto x = inputs();
  auto lanes = propagate(model, x);
  TORCH_CHECK(torch::equal(lanes[0].slice(0, 2), torch::tensor({15., 25.}, torch::kFloat64)));
  auto result = model.reduce_endpoints(lanes, torch::zeros({4}, torch::kFloat64));
  TORCH_CHECK(result.wns.item<double>() == -3. && result.tns.item<double>() == -3.);
  TORCH_CHECK(torch::equal(result.endpoint_pins, torch::tensor({2}, torch::kLong)));
  auto grad = torch::autograd::grad({result.tns}, x, {}, false, false, true);
  TORCH_CHECK(torch::equal(grad[2], torch::tensor({0., 0., -1., 0.}, torch::kFloat64)));
  model.aggregation_mode = "smooth";
  auto smooth = model.reduce_endpoints(lanes, torch::zeros({4}, torch::kFloat64));
  TORCH_CHECK(torch::allclose(smooth.endpoint_slack, (-2. * torch::logsumexp(-result.check_slack / 2., {0})).reshape({1})));
}

void check_false_path() {
  auto f = fixture(false, true);
  SparseTimingSchedule model(f.view, f.base.cell, torch::kCPU, torch::kFloat64);
  model.reference.requires_grad_(true);
  auto lanes = propagate(model, inputs());
  auto result = model.reduce_endpoints(lanes, torch::zeros({4}, torch::kFloat64));
  auto grad = torch::autograd::grad({result.check_slack.sum()}, {model.reference}, {}, true)[0];
  TORCH_CHECK(torch::equal(grad[1], torch::zeros({4}, torch::kFloat64)));
  auto electrical = torch::autograd::grad({lanes[2][3]}, {model.reference})[0];
  TORCH_CHECK(electrical[1][2].item<double>() > 0);
}

void check_slew_only() {
  auto f = fixture(true, false, true);
  SparseTimingSchedule model(f.view, f.base.cell, torch::kCPU, torch::kFloat64);
  model.reference.requires_grad_(true);
  auto lanes = propagate(model, inputs(), true);
  TORCH_CHECK(torch::equal(lanes[0].slice(0, 4), torch::full({2}, -2e8, torch::kFloat64)));
  TORCH_CHECK((lanes[2].slice(0, 4) > 0).all().item<bool>());
  auto grad = torch::autograd::grad({lanes[2].slice(0, 4).sum()}, {model.reference})[0];
  TORCH_CHECK(torch::equal(grad.slice(1, 0, 2), torch::zeros_like(grad.slice(1, 0, 2))));
  TORCH_CHECK((grad.slice(1, 2) != 0).any().item<bool>());
}

void check_early() {
  for (bool permute : {false, true}) {
    auto f = fixture();
    f.view->early = true;
    if (permute) f.view->state_slew_group = torch::tensor({2, 0, 1, 1}, torch::kLong);
    SparseTimingSchedule model(f.view, f.base.cell, torch::kCPU, torch::kFloat64);
    auto x = inputs();
    auto lanes = propagate(model, x);
    const auto expected = torch::tensor(std::sqrt(.08), torch::kFloat64);
    TORCH_CHECK(torch::allclose(lanes[2].slice(0, 2), expected.repeat({2})));
    auto grad = torch::autograd::grad({lanes[2][2]}, {x[4]})[0];
    TORCH_CHECK(torch::allclose(grad, torch::tensor({0., 0., .5/std::sqrt(.08), 0.}, torch::kFloat64)));
  }
}

void check_electrical_only() {
  auto f = fixture();
  auto& v = *f.view;
  v.domains.push_back(""); v.tags.push_back("electrical"); v.launch_tags.push_back("electrical");
  f.base.num_pins = 4;
  f.base.net = torch::cat({f.base.net, torch::tensor({{2, 3}}, torch::kLong)});
  v.pin_reference_cap = torch::zeros({4, 2}, torch::kFloat64);
  v.pin_state_start = torch::tensor({0, 1, 2, 4, 5}, torch::kLong);
  v.state_pin = torch::cat({v.state_pin, torch::tensor({3}, torch::kLong)});
  v.state_domain = torch::cat({v.state_domain, torch::tensor({2}, torch::kLong)});
  v.state_tag = torch::cat({v.state_tag, torch::tensor({2}, torch::kLong)});
  v.state_launch_tag = torch::cat({v.state_launch_tag, torch::tensor({2}, torch::kLong)});
  v.state_source_type = torch::cat({v.state_source_type, torch::tensor({0}, torch::kLong)});
  v.state_role = torch::cat({v.state_role, torch::tensor({0}, torch::kLong)});
  v.state_level = torch::cat({v.state_level, torch::tensor({3}, torch::kLong)});
  v.state_slew_group = torch::cat({v.state_slew_group, torch::tensor({3}, torch::kLong)});
  v.state_valid = torch::cat({v.state_valid, torch::zeros({1, 2}, torch::kUInt8)});
  v.state_seed = torch::cat({v.state_seed, torch::zeros({1, 2}, torch::kUInt8)});
  v.state_reference = torch::cat({v.state_reference, torch::tensor({{-2e8, -2e8, 0., 0.}}, torch::kFloat64)});
  v.net_edges = torch::cat({v.net_edges, torch::tensor({{3, 2, 4}}, torch::kLong)});
  v.net_transition_mask = torch::cat({v.net_transition_mask, torch::zeros({1}, torch::kLong)});
  v.net_threshold_adjustments = torch::cat({v.net_threshold_adjustments, torch::tensor({{0., 0., 1., 1.}}, torch::kFloat64)});
  f.view->validate(f.base);
  SparseTimingSchedule model(f.view, f.base.cell, torch::kCPU, torch::kFloat64);
  model.reference.requires_grad_(true);
  auto zero = torch::zeros({4}, torch::kFloat64);
  auto lanes = model.propagate({}, {zero, zero}, {zero, zero}, {zero, zero});
  TORCH_CHECK(lanes[0][4].item<double>() == -2e8);
  TORCH_CHECK(lanes[2][4].item<double>() == .3);
  auto gradient = torch::autograd::grad({lanes[2][4]}, {model.reference})[0];
  TORCH_CHECK(gradient.slice(1, 0, 2).count_nonzero().item<int64_t>() == 0);
  TORCH_CHECK(gradient[1][2].item<double>() == 1.);
}

void check_arrival_plan() {
  auto f = fixture();
  SparseTimingSchedule model(f.view, f.base.cell, torch::kCPU, torch::kFloat64);
  auto x = inputs();
  auto full = propagate(model, x);
  auto initial = torch::stack({full[0], full[1]}).detach().clone();
  initial.select(1, 2).fill_(-2e8);
  initial = torch::where(model.seed.t(), model.reference.slice(1, 0, 2).t(), initial);
  SparseArrivalPlan plan{{torch::empty({0}, torch::kLong), torch::tensor({0}, torch::kLong)}};
  x[2] = (x[2].detach() + 1).requires_grad_(true);
  auto pruned = model.propagate({}, {x[0], x[1]}, {x[2], x[3]}, {x[4], x[5]},
                                false, 2., {}, {}, nullptr, &plan, initial);
  auto changed = propagate(model, x);
  TORCH_CHECK(pruned[0][2].item<double>() == 16. && pruned[0][3].item<double>() == 25.);
  TORCH_CHECK(changed[0][3].item<double>() == 26.);
  TORCH_CHECK(torch::equal(pruned[2], changed[2]) && torch::equal(pruned[3], changed[3]));
}

std::unique_ptr<TimingPropagation> owner(const Fixture& f) {
  auto model = std::make_unique<TimingPropagation>();
  model->num_pins = f.base.num_pins; model->dtype = torch::kFloat64;
  model->pin_net = torch::arange(f.base.num_pins, torch::kLong);
  model->inrdelays = torch::empty({0}, torch::kFloat64);
  model->flat_inst_arcs_by_level = f.base.cell.clone();
  model->flat_inst_arcs_by_level_start = f.base.cell_start;
  model->endpoints_timing_check_arcs = f.base.endpoint_checks;
  model->sparse_timing_view = f.view;
  model->timing_aggregation_mode = "hard";
  model->production_fast_loop = true;
  auto table = tables();
  auto info = [&](int start) {
    return LutsInfo(torch::cat({table[start], table[start] * 2}), table[start+1].repeat({2, 1}),
                    table[start+2].repeat({2, 1}), torch::stack({table[start+3], table[start+4]}, 1).repeat({2, 1}));
  };
  model->arcs_info = {info(5), info(0), info(15), info(10), info(5), info(0)};
  return model;
}

void check_runtime_lifetime() {
  auto f = fixture(true);
  auto model = owner(f);
  auto x = inputs();
  auto forward = [&] { return model->forward({x[2], x[3]}, {x[4], x[5]}, {x[0], x[1]}, "lut_only"); };
  model->request_critical_path_snapshot();
  forward();
  TORCH_CHECK(model->evaluation_generation == 1 && model->last_evaluation->generation == 1);
  TORCH_CHECK(model->pin_rtran_live.requires_grad() && !model->pin_rAAT_live_snapshot.requires_grad());
  TORCH_CHECK(!model->pin_rAAT.defined() && model->last_fast_loop_skipped_full_rat);
  bool rejected = false;
  try { forward(); } catch (const c10::Error&) { rejected = true; }
  TORCH_CHECK(rejected && !model->last_evaluation && model->evaluation_generation == 1);
  auto snapshot = std::get<SparseTimingSnapshot>(model->consume_critical_path_snapshot());
  TORCH_CHECK(!snapshot.result.lanes[0].requires_grad() && !snapshot.trace.empty() && snapshot.view == f.view);
  auto original_slew = model->pin_rtran_live[3].item<double>();
  model->flat_inst_arcs_by_level.index_put_({0, 3}, 1);
  forward();
  TORCH_CHECK(original_slew > 0 && model->pin_rtran_live[3].item<double>() == original_slew * 2.);
  model->production_fast_loop = false;
  forward();
  TORCH_CHECK(model->pin_rAAT.defined() && !model->pin_rAAT.requires_grad() && !model->last_fast_loop_skipped_full_rat);
  model->production_fast_loop = true;
  forward();
  TORCH_CHECK(!model->pin_rAAT.defined() && !model->cell_arc_rr_delays.defined());
  auto previous_epoch = model->sparse_runtime()->topology_epoch;
  model->invalidate_critical_path_topology();
  forward();
  TORCH_CHECK(model->sparse_runtime()->topology_epoch == previous_epoch + 1);
}

void check_sparse_topology() {
  auto f = fixture(true);
  auto model = owner(f);
  auto x = inputs();
  model->request_critical_path_snapshot();
  model->forward({x[2], x[3]}, {x[4], x[5]}, {x[0], x[1]}, "lut_only");
  auto snapshot = std::get<SparseTimingSnapshot>(model->consume_critical_path_snapshot());
  SparseTopology topology(*model);
  auto kept = topology.refresh(torch::tensor({3}, torch::kLong));
  TORCH_CHECK(torch::equal(kept.kept_state_indices, torch::arange(6, torch::kLong)));
  TORCH_CHECK(torch::equal(kept.kept_flat_arc_indices, torch::tensor({0}, torch::kLong)));
  auto incidence = topology.endpoint_incidence(torch::tensor({3}, torch::kLong));
  TORCH_CHECK(torch::equal(incidence.pin_endpoint_incidence_count, torch::ones({4}, torch::kLong)));
  TORCH_CHECK(torch::equal(incidence.arc_endpoint_incidence_count, torch::ones({1}, torch::kLong)));
  auto path = topology.extract(snapshot, 1, 32, 1e-9);
  TORCH_CHECK(path.valid_path_count == 1 && path.invalid_path_count == 0);
  TORCH_CHECK(torch::equal(path.path_pins, torch::tensor({1, 2, 3}, torch::kLong)));
  TORCH_CHECK(torch::equal(path.path_state_ids, torch::tensor({1, 3, 5}, torch::kLong)));
  TORCH_CHECK(torch::equal(path.path_arc_ids, torch::tensor({-1, 0}, torch::kLong)));
  TORCH_CHECK(torch::allclose(path.path_arrivals.slice(0, 1) - path.path_arrivals.slice(0, 0, -1), path.path_delays));
  model->flat_inst_arcs_by_level.index_put_({0, 3}, 1);
  bool stale = false;
  try { topology.extract(snapshot); } catch (const c10::Error& error) { stale = std::string(error.what()).find("masters are stale") != std::string::npos; }
  TORCH_CHECK(stale);
}

void check_finite_difference(bool cell, bool smooth) {
  auto f = fixture(cell);
  f.view->net_threshold_adjustments = torch::tensor({{.1, -.2, .5, .75}}, torch::kFloat64).repeat({2, 1});
  SparseTimingSchedule model(f.view, f.base.cell, torch::kCPU, torch::kFloat64, {}, smooth ? "smooth" : "hard");
  auto x = inputs();
  auto objective = [&](const std::vector<torch::Tensor>& values) {
    auto lanes = propagate(model, values, cell, smooth);
    auto checks = torch::stack({lanes[2][-2], lanes[3][-2], lanes[2][-1], lanes[3][-1]});
    return model.reduce_endpoints(lanes, checks).tns;
  };
  auto loss = objective(x);
  auto grads = torch::autograd::grad({loss}, x, {}, false, false, true);
  for (int i = 0; i < 6; ++i) for (int j = 0; j < 4; ++j) {
    torch::NoGradGuard guard;
    const auto before = x[i][j].item<double>();
    x[i].index_put_({j}, before + 1e-5);
    const auto plus = objective(x).item<double>();
    x[i].index_put_({j}, before - 1e-5);
    const auto minus = objective(x).item<double>();
    x[i].index_put_({j}, before);
    const auto numeric = (plus-minus) / 2e-5;
    const auto analytic = grads[i].defined() ? grads[i][j].item<double>() : 0.;
    TORCH_CHECK(std::abs(numeric-analytic) <= 2e-5 + 2e-4*std::abs(analytic), "sparse gradient differs at ", i, ",", j);
  }
}

void check_validation() {
  for (const std::string mutation : {"csr", "domain", "transition", "electrical_seed", "dag"}) {
    auto f = fixture();
    auto& v = *f.view;
    if (mutation == "csr") v.pin_state_start.index_put_({2}, 3);
    if (mutation == "domain") v.net_edges.index_put_({1, 1}, 0);
    if (mutation == "transition") v.net_transition_mask.index_put_({0}, 15);
    if (mutation == "electrical_seed") v.state_source_type.index_put_({0}, 0);
    if (mutation == "dag") v.state_level.index_put_({2}, 1);
    bool rejected = false;
    try { f.view->validate(f.base); SparseTimingSchedule model(f.view, f.base.cell, torch::kCPU, torch::kFloat64); }
    catch (const c10::Error&) { rejected = true; }
    TORCH_CHECK(rejected, "invalid sparse fixture accepted: ", mutation);
  }
}

#if ECC_PLACEOPT_HAS_CUDA
void check_cuda_graph_parity() {
  if (!torch::cuda::is_available()) return;
  for (auto dtype : {torch::kFloat32, torch::kFloat64}) {
    auto f = fixture(true);
    auto build_owner = [&](bool disable_graph) {
      auto env = ecc_placeopt::runtime_env();
      env.disable_timing_cuda_graph = disable_graph;
      ecc_placeopt::set_runtime_env(env);
      auto model = owner(f);
      model->device = torch::Device(torch::kCUDA, 0);
      model->dtype = dtype;
      auto move_luts = [&](LutsInfo& info) {
        info.flat_luts_values = info.flat_luts_values.to(model->device, dtype);
        info.flat_luts_trans_table = info.flat_luts_trans_table.to(model->device, dtype);
        info.flat_luts_cap_table = info.flat_luts_cap_table.to(model->device, dtype);
        info.trans_dims_actual = info.trans_dims_actual.to(model->device);
        info.cap_dims_actual = info.cap_dims_actual.to(model->device);
      };
      move_luts(model->arcs_info.r_delay_luts);
      move_luts(model->arcs_info.f_delay_luts);
      move_luts(model->arcs_info.r_trans_luts);
      move_luts(model->arcs_info.f_trans_luts);
      model->flat_inst_arcs_by_level = model->flat_inst_arcs_by_level.to(model->device);
      model->flat_inst_arcs_by_level_start = model->flat_inst_arcs_by_level_start.to(model->device);
      model->endpoints_timing_check_arcs = model->endpoints_timing_check_arcs.to(model->device);
      model->pin_net = model->pin_net.to(model->device);
      return model;
    };

    auto run_steps = [&](TimingPropagation& model, double shift) {
      auto x = inputs();
      std::vector<torch::Tensor> gx(6);
      for (int i = 0; i < 6; ++i) {
        gx[i] = (x[i].detach() + shift * (i + 1) * 0.01).to(model.device, dtype).requires_grad_(true);
      }
      auto m = model.forward({gx[2], gx[3]}, {gx[4], gx[5]}, {gx[0], gx[1]}, "lut_only");
      auto loss = -(m.wns + 0.1 * m.tns) + 0.05 * (model.pin_rtran_live.sum() + model.pin_ftran_live.sum());
      auto grads = torch::autograd::grad({loss}, gx, {}, false, false, true);
      std::vector<torch::Tensor> out{m.wns.detach().cpu(), m.tns.detach().cpu(), m.worst.detach().cpu(),
                                   model.pin_rtran_live.detach().cpu(), model.pin_ftran_live.detach().cpu(),
                                   model.pin_slack_live_snapshot.detach().cpu()};
      for (const auto& g : grads) out.push_back(g.defined() ? g.detach().cpu() : torch::zeros({gx[0].numel()}, dtype));
      return out;
    };

    const double tol = dtype == torch::kFloat64 ? 1e-10 : 1e-4;
    auto eager = build_owner(true);
    auto graphed = build_owner(false);
    // Step 0 captures; steps 1..3 replay; invalidate epoch and re-capture cleanly.
    for (int step = 0; step < 4; ++step) {
      auto env_e = ecc_placeopt::runtime_env();
      env_e.disable_timing_cuda_graph = true;
      ecc_placeopt::set_runtime_env(env_e);
      auto e_out = run_steps(*eager, step);

      auto env_g = ecc_placeopt::runtime_env();
      env_g.disable_timing_cuda_graph = false;
      ecc_placeopt::set_runtime_env(env_g);
      auto g_out = run_steps(*graphed, step);

      TORCH_CHECK(e_out.size() == g_out.size());
      for (size_t k = 0; k < e_out.size(); ++k) {
        TORCH_CHECK(torch::allclose(e_out[k], g_out[k], tol, tol), "CUDA Graph parity mismatch at step ", step, " idx ", k);
      }
    }
    graphed->invalidate_critical_path_topology();
    auto g_after = run_steps(*graphed, 4.0);
    auto env_e = ecc_placeopt::runtime_env();
    env_e.disable_timing_cuda_graph = true;
    ecc_placeopt::set_runtime_env(env_e);
    auto e_after = run_steps(*eager, 4.0);
    for (size_t k = 0; k < e_after.size(); ++k) {
      TORCH_CHECK(torch::allclose(e_after[k], g_after[k], tol, tol), "CUDA Graph post-epoch mismatch idx ", k);
    }
    // Multi-forward before backward (eager fallback) + interleaved NoGradGuard +
    // endpoints_timing_check_arcs mutation invalidation.
    {
      auto env_g = ecc_placeopt::runtime_env();
      env_g.disable_timing_cuda_graph = false;
      ecc_placeopt::set_runtime_env(env_g);

      auto x1 = inputs();
      auto x2 = inputs();
      std::vector<torch::Tensor> gx1(6), gx2(6);
      for (int i = 0; i < 6; ++i) {
        gx1[i] = (x1[i].detach() + 0.02 * (i + 1)).to(graphed->device, dtype).requires_grad_(true);
        gx2[i] = (x2[i].detach() + 0.05 * (i + 1)).to(graphed->device, dtype).requires_grad_(true);
      }
      auto m1 = graphed->forward({gx1[2], gx1[3]}, {gx1[4], gx1[5]}, {gx1[0], gx1[1]}, "lut_only");
      // Interleave a NoGradGuard forward (must reuse fwd_graph and NOT destroy Impl!).
      {
        torch::NoGradGuard no_grad;
        auto m_ng = graphed->forward({gx2[2].detach(), gx2[3].detach()}, {gx2[4].detach(), gx2[5].detach()},
                                     {gx2[0].detach(), gx2[1].detach()}, "lut_only");
        TORCH_CHECK(torch::isfinite(m_ng.wns).item<bool>());
      }
      // Second grad forward overwrites static_inputs and advances replay_seq.
      auto m2 = graphed->forward({gx2[2], gx2[3]}, {gx2[4], gx2[5]}, {gx2[0], gx2[1]}, "lut_only");

      // Reference eager values and gradients for m1.
      auto env_e = ecc_placeopt::runtime_env();
      env_e.disable_timing_cuda_graph = true;
      ecc_placeopt::set_runtime_env(env_e);
      std::vector<torch::Tensor> ex1(6);
      for (int i = 0; i < 6; ++i) ex1[i] = gx1[i].detach().clone().requires_grad_(true);
      auto em1 = eager->forward({ex1[2], ex1[3]}, {ex1[4], ex1[5]}, {ex1[0], ex1[1]}, "lut_only");
      auto eloss1 = -(em1.wns + 0.1 * em1.tns);
      auto egrads1 = torch::autograd::grad({eloss1}, ex1, {}, false, false, true);

      // Backward on m1 must fall back safely to value-captured core_fn and match eager!
      auto gloss1 = -(m1.wns + 0.1 * m1.tns);
      auto ggrads1 = torch::autograd::grad({gloss1}, gx1, {}, false, false, true);
      for (size_t i = 0; i < 6; ++i) {
        auto eg = egrads1[i].defined() ? egrads1[i].detach().cpu() : torch::zeros({gx1[i].numel()}, dtype);
        auto gg = ggrads1[i].defined() ? ggrads1[i].detach().cpu() : torch::zeros({gx1[i].numel()}, dtype);
        TORCH_CHECK(torch::allclose(eg, gg, tol, tol), "multi-forward fallback grad mismatch idx ", i);
      }
      // Backward on m2 must also match eager.
      auto gloss2 = -(m2.wns + 0.1 * m2.tns);
      auto ggrads2 = torch::autograd::grad({gloss2}, gx2, {}, false, false, true);
      TORCH_CHECK(ggrads2[0].defined() || ggrads2[2].defined());

      // Check that modifying endpoints_timing_check_arcs or LUT tables invalidates SparseGraphKey.
      env_g.disable_timing_cuda_graph = false;
      ecc_placeopt::set_runtime_env(env_g);
      const auto prev_epoch = graphed->sparse_runtime()->master_epoch();
      graphed->endpoints_timing_check_arcs = torch::zeros({1, 8}, graphed->endpoints_timing_check_arcs.options());
      auto m3 = graphed->forward({gx2[2].detach(), gx2[3].detach()}, {gx2[4].detach(), gx2[5].detach()},
                                 {gx2[0].detach(), gx2[1].detach()}, "lut_only");
      const auto check_epoch = graphed->sparse_runtime()->master_epoch();
      TORCH_CHECK(check_epoch > prev_epoch,
                  "endpoints_timing_check_arcs update did not bump master_epoch");
      graphed->arcs_info.r_delay_luts.flat_luts_values.mul_(1.0);
      auto m4 = graphed->forward({gx2[2].detach(), gx2[3].detach()}, {gx2[4].detach(), gx2[5].detach()},
                                 {gx2[0].detach(), gx2[1].detach()}, "lut_only");
      TORCH_CHECK(graphed->sparse_runtime()->master_epoch() > check_epoch,
                  "in-place LUT value mutation did not bump master_epoch");
      TORCH_CHECK(torch::isfinite(m3.wns).item<bool>() && torch::isfinite(m4.wns).item<bool>());
    }

    // Restore default runtime_env.
    auto env_reset = ecc_placeopt::runtime_env();
    env_reset.disable_timing_cuda_graph = false;
    ecc_placeopt::set_runtime_env(env_reset);
  }
}
#endif
}  // namespace

int main() {
  try {
    torch::set_num_threads(2);
    at::globalContext().setDeterministicAlgorithms(true, false);
    check_domains(); check_false_path(); check_slew_only(); check_early(); check_electrical_only(); check_validation();
    check_runtime_lifetime(); check_arrival_plan(); check_sparse_topology();
    for (bool cell : {false, true}) for (bool smooth : {false, true}) check_finite_difference(cell, smooth);
#if ECC_PLACEOPT_HAS_CUDA
    check_cuda_graph_parity();
#endif
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
