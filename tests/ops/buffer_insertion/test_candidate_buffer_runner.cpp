#include <ecc_placeopt/ops/buffer_insertion/buffer_commit.h>
#include <ecc_placeopt/ops/buffer_insertion/candidate_buffer_runner.h>
#include <ecc_placeopt/flows/candidate_buffering.h>

#include <cmath>
#include <iostream>

using namespace ecc_placeopt::ops;

namespace {

BufferDeviceLut device_lut() {
  BufferDeviceLut lut;
  lut.input_cap_by_size = torch::tensor({1.0, 2.0}, torch::kFloat64);
  lut.input_slew_axis = torch::tensor({0.0, 1.0}, torch::kFloat64);
  lut.output_load_axis = torch::tensor({0.0, 2.0}, torch::kFloat64);
  lut.delay_lut = torch::tensor({{{1.0, 2.0}, {3.0, 4.0}}, {{2.0, 3.0}, {4.0, 5.0}}}, torch::kFloat64);
  lut.output_slew_lut = torch::tensor({{{0.5, 1.0}, {1.5, 2.0}}, {{0.7, 1.2}, {1.7, 2.2}}}, torch::kFloat64);
  return lut;
}

PackedCandidateTopology topology() {
  PackedCandidateTopology p;
  p.net_ids = torch::tensor({7}, torch::kLong);
  p.net_topo_start = torch::tensor({0, 3}, torch::kLong);
  p.net_edge_start = torch::tensor({0, 2}, torch::kLong);
  p.net_sink_start = torch::tensor({0, 1}, torch::kLong);
  p.net_flat_topo_sort = torch::tensor({0, 1, 2}, torch::kLong);
  p.pin_fa = torch::tensor({-1, 0, 1}, torch::kLong);
  p.edge_start = torch::tensor({0, 1, 2, 2}, torch::kLong);
  p.flat_pin_to = torch::tensor({1, 2}, torch::kLong);
  p.edge_resistance = torch::tensor({0.0, 1.0, 1.0}, torch::kFloat64);
  p.edge_capacitance = torch::tensor({0.0, 0.2, 0.2}, torch::kFloat64);
  p.node_capacitance = torch::tensor({0.0, 0.0, 1.0}, torch::kFloat64);
  p.driver_arrival = torch::tensor({0.0}, torch::kFloat64);
  p.driver_slew = torch::tensor({0.1}, torch::kFloat64);
  p.sink_node_id = torch::tensor({2}, torch::kLong);
  p.sink_net_index = torch::tensor({0}, torch::kLong);
  p.sink_pin_id = torch::tensor({42}, torch::kLong);
  p.driver_pin_id = torch::tensor({10}, torch::kLong);
  p.candidate_node_id = torch::tensor({1}, torch::kLong);
  p.candidate_net_id = torch::tensor({7}, torch::kLong);
  p.net_candidate_start = torch::tensor({0, 1}, torch::kLong);
  p.flat_candidate_by_net = torch::tensor({0}, torch::kLong);
  return p;
}

}  // namespace

int main() {
  try {
    BufferState state;
    state.activation = torch::zeros({1, 2}, torch::TensorOptions().dtype(torch::kFloat64).requires_grad(true));
    BufferDriveLibrary library;
    library.drives = {{0, "BUF_X8", 8, 1, 8., 1., 1., .5},
                      {1, "BUF_X12", 12, 1, 12., 2., 2., .7}};
    library.device_lut = device_lut();
    auto provider = std::make_shared<CandidateTimingProvider>(topology(), state, library);
    CandidateBufferRunner runner(provider, state, torch::tensor({0}, torch::kLong),
                                  torch::tensor({7}, torch::kLong), torch::tensor({101}, torch::kLong));

    int objective_calls = 0;
    const auto run = runner.run(4, 1.0, [&] {
      const auto timing = provider->forward(torch::tensor({0.0}, torch::kFloat64),
                                             torch::tensor({0.1}, torch::kFloat64));
      auto loss = timing.sink_arrival.sum() * 0.0;
      // The first probe exposes two negative raw gradients.  After the
      // action, the synthetic restore score makes the initial state better,
      // exercising best-round restoration and terminal reevaluation.
      if (objective_calls++ == 0) {
        loss = loss - 2.0 * runner.state().activation[0][0] - runner.state().activation[0][1];
      } else {
        loss = loss - 2.0 * runner.state().activation[0][0]
               - runner.state().activation[0][1] + 10.0 * runner.state().activation.sum();
      }
      return CandidateObjectiveSnapshot{loss, std::numeric_limits<double>::quiet_NaN(), 0., 0., 0., 0.};
    });
    TORCH_CHECK(run.rounds.size() == 2, "runner did not stop after all candidates became active");
    TORCH_CHECK(run.rounds[0].transition.accepted_count() == 1, "runner did not accept the first action");
    TORCH_CHECK(run.best_round == 0 && run.restore_needed, "runner did not restore the best round");
    TORCH_CHECK((runner.state().activation == 0.).all().item<bool>(), "restored activation is not zero");
    TORCH_CHECK(std::abs(run.terminal.loss.item<double>()) < 1e-12, "restored terminal objective differs");

    // Equal loss must choose the smaller ns/pF electrical excess.
    // Initial: 1 ns + .1 pF; terminal: .5 ns + .2 pF.
    auto make_terms = [](std::optional<double> slew, std::optional<double> cap) {
      ecc_placeopt::TimingObjectiveTerms t;
      t.valid = slew.has_value() || cap.has_value();
      if (slew) t.raw_terms[1] = torch::tensor(*slew, torch::kFloat64);
      if (cap) t.raw_terms[2] = torch::tensor(*cap, torch::kFloat64);
      return t;
    };
    const auto tied = runner.run(1, 1.0, [&] {
      const auto active = runner.state().activation.sum();
      const bool terminal = active.item<double>() > 0.;
      // Both discrete endpoints have loss 7, with a negative insertion
      // derivative at the initial state.
      const auto loss = 7. - active + active * active;
      const auto slew = terminal ? .5 : 1.;
      const auto cap = terminal ? .2 : .1;
      const auto electrical = ecc_placeopt::flows::candidate_objective_electrical_metrics(
          make_terms(slew * 1000., cap * 1000.), 10., 20.);
      TORCH_CHECK(electrical.first == slew && electrical.second == cap,
                  "raw ps/fF terms did not become ns/pF");
      return CandidateObjectiveSnapshot{loss, 7., -10., -20., electrical.first, electrical.second};
    });
    TORCH_CHECK(tied.best_round == 1 && !tied.restore_needed && runner.state().activation.sum().item<double>() == 1.,
                "equal-loss restore key did not use converted objective terms");
    const auto fallback = ecc_placeopt::flows::candidate_objective_electrical_metrics(
        make_terms(std::nullopt, std::nullopt), 3., 4.);
    TORCH_CHECK(fallback.first == 3. && fallback.second == 4., "missing raw terms lost report fallback");
    const auto zero = ecc_placeopt::flows::candidate_objective_electrical_metrics(
        make_terms(0., 0.), 3., 4.);
    TORCH_CHECK(zero.first == 0. && zero.second == 0., "zero raw terms used report fallback");
    const auto absent = ecc_placeopt::flows::candidate_objective_electrical_metrics(
        ecc_placeopt::TimingObjectiveTerms{}, {}, {});
    TORCH_CHECK(std::isnan(absent.first) && std::isnan(absent.second), "missing metrics became finite");

    CandidateSet set;
    set.candidates.push_back(BufferCandidate{101, 7, 10, 42, 1, .25, 2, 123, 456, -101, {42}});
    set.nets.push_back(CandidateNet{7, "n7", 10, "U0/Y"});
    set.candidate_net_index = torch::tensor({0}, torch::kLong);
    {
      torch::NoGradGuard guard;
      state.activation.zero_();
      state.activation.index_put_({0, 1}, 1.);
    }
    std::vector<std::string> pin_names(43);
    pin_names[10] = "U0/Y";
    pin_names[42] = "U1/A";
    auto request = build_buffer_commit_request(set, state, library, torch::tensor({101}, torch::kLong),
                                               pin_names);
    TORCH_CHECK(request.actions.size() == 1, "commit request lost active candidate");
    TORCH_CHECK(request.actions[0].buffer_master_name == "BUF_X12" && request.actions[0].load_pin_names.size() == 1,
                "commit request did not preserve typed drive/load partition");
    TORCH_CHECK(!request.action_digest.empty(), "commit request digest is empty");
    TORCH_CHECK(buffer_commit_action_digest({}) ==
                    "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
                "native action digest is not SHA-256 over the canonical empty payload");

    // Multi-round / nested candidates must emit upstream actions (shallower depth, larger sink
    // partition, smaller split_ratio) before downstream ones regardless of candidate_id order.
    CandidateSet topo_set;
    topo_set.nets.push_back(CandidateNet{7, "n7", 10, "U0/Y"});
    topo_set.candidates.push_back(BufferCandidate{200, 7, 1, 2, 1, .50, 1, 200, 200, -200, {42}});
    topo_set.candidates.push_back(BufferCandidate{201, 7, 0, 1, 2, .67, 0, 150, 150, -201, {42, 43}});
    topo_set.candidates.push_back(BufferCandidate{202, 7, 0, 1, 1, .33, 0, 100, 100, -202, {42, 43}});
    topo_set.candidates.push_back(BufferCandidate{203, 7, 0, 1, 1, .33, 0, 50, 50, -203, {41, 42, 43}});
    topo_set.candidate_net_index = torch::tensor({0, 0, 0, 0}, torch::kLong);
    BufferState topo_state{torch::zeros({4, 2}, torch::kDouble)};
    {
      torch::NoGradGuard guard;
      for (int64_t r = 0; r < 4; ++r) topo_state.activation.index_put_({r, 1}, 1.);
    }
    std::vector<std::string> topo_pins(44);
    topo_pins[10] = "U0/Y";
    topo_pins[41] = "U3/A";
    topo_pins[42] = "U1/A";
    topo_pins[43] = "U2/A";
    auto topo_req = build_buffer_commit_request(topo_set, topo_state, library,
                                                torch::tensor({200, 201, 202, 203}, torch::kLong), topo_pins);
    TORCH_CHECK(topo_req.actions.size() == 4, "topo ordering dropped actions");
    TORCH_CHECK(topo_req.actions[0].segment_tree_depth == 0 && topo_req.actions[0].load_pin_names.size() == 3,
                "largest depth-0 partition must commit first");
    TORCH_CHECK(topo_req.actions[1].segment_tree_depth == 0 && topo_req.actions[1].load_pin_names.size() == 2 &&
                    std::abs(topo_req.actions[1].segment_split_ratio - .33) < 1e-6,
                "upstream split (.33) must commit before downstream split (.67)");
    TORCH_CHECK(topo_req.actions[2].segment_tree_depth == 0 && topo_req.actions[2].load_pin_names.size() == 2 &&
                    std::abs(topo_req.actions[2].segment_split_ratio - .67) < 1e-6,
                "downstream split (.67) ordering mismatch");
    TORCH_CHECK(topo_req.actions[3].segment_tree_depth == 1 && topo_req.actions[3].load_pin_names.size() == 1,
                "deeper depth-1 action must commit after depth-0 ancestors");

    std::cout << "candidate buffer runner: ok\n";
  } catch (const std::exception& error) {
    std::cerr << "candidate buffer runner: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
