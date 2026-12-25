#include <ecc_placeopt/ops/net_subgraph_timing/candidate_transfer.h>
#include <torch/serialize.h>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) { std::cerr << "usage: eval_candidate_transfer <input.pt> <output.pt>\n"; return 2; }
  try {
    using namespace ecc_placeopt::ops;
    std::ifstream source(argv[1], std::ios::binary);
    TORCH_CHECK(source, "cannot read candidate fixtures");
    const std::vector<char> bytes((std::istreambuf_iterator<char>(source)), {});
    const auto fixtures = torch::pickle_load(bytes).toGenericDict();
    c10::Dict<std::string, torch::Tensor> result;
    for (const auto& fixture : fixtures) {
      const std::string label = fixture.key().toStringRef();
      const auto row = fixture.value().toGenericDict();
      const auto inputs = row.at("input").toGenericDict();
      const auto adjoints = row.at("adjoints").toGenericDict();
      CandidateTransferInput input;
      input.topo = inputs.at("topo").toTensor();
      input.starts = inputs.at("starts").toTensor();
      input.parents = inputs.at("parents").toTensor();
      input.child_starts = inputs.at("child_starts").toTensor();
      input.children = inputs.at("children").toTensor();
      input.resistance = inputs.at("resistance").toTensor();
      input.node_cap = inputs.at("node_cap").toTensor();
      input.edge_cap = inputs.at("edge_cap").toTensor();
      input.driver_arrival = inputs.at("driver_arrival").toTensor();
      input.driver_slew = inputs.at("driver_slew").toTensor();
      input.candidate_nodes = inputs.at("candidate_nodes").toTensor();
      input.activation = inputs.at("activation").toTensor();
      input.input_cap = inputs.at("input_cap").toTensor();
      input.delay = inputs.at("delay").toTensor();
      input.output_slew = inputs.at("output_slew").toTensor();
      input.sinks = inputs.at("sinks").toTensor();
      input.sink_nets = inputs.at("sink_nets").toTensor();
      std::vector<torch::Tensor> parameters;
      input.resistance = input.resistance.detach().clone().requires_grad_(true);
      parameters.push_back(input.resistance);
      input.node_cap = input.node_cap.detach().clone().requires_grad_(true);
      parameters.push_back(input.node_cap);
      input.edge_cap = input.edge_cap.detach().clone().requires_grad_(true);
      parameters.push_back(input.edge_cap);
      input.driver_arrival = input.driver_arrival.detach().clone().requires_grad_(true);
      parameters.push_back(input.driver_arrival);
      input.driver_slew = input.driver_slew.detach().clone().requires_grad_(true);
      parameters.push_back(input.driver_slew);
      input.activation = input.activation.detach().clone().requires_grad_(true);
      parameters.push_back(input.activation);
      input.input_cap = input.input_cap.detach().clone().requires_grad_(true);
      parameters.push_back(input.input_cap);
      input.delay = input.delay.detach().clone().requires_grad_(true);
      parameters.push_back(input.delay);
      input.output_slew = input.output_slew.detach().clone().requires_grad_(true);
      parameters.push_back(input.output_slew);
      const auto output = candidate_transfer_apply(input);
      auto loss = torch::zeros({}, input.node_cap.options());
      result.insert(label + "/forward.lout", output.lout);
      loss = loss + (output.lout * adjoints.at("lout").toTensor()).sum();
      result.insert(label + "/forward.lin", output.lin);
      loss = loss + (output.lin * adjoints.at("lin").toTensor()).sum();
      result.insert(label + "/forward.effective_node_cap", output.effective_node_cap);
      loss = loss + (output.effective_node_cap * adjoints.at("effective_node_cap").toTensor()).sum();
      result.insert(label + "/forward.arrival_in", output.arrival_in);
      loss = loss + (output.arrival_in * adjoints.at("arrival_in").toTensor()).sum();
      result.insert(label + "/forward.arrival_out", output.arrival_out);
      loss = loss + (output.arrival_out * adjoints.at("arrival_out").toTensor()).sum();
      result.insert(label + "/forward.slew_in", output.slew_in);
      loss = loss + (output.slew_in * adjoints.at("slew_in").toTensor()).sum();
      result.insert(label + "/forward.slew_out", output.slew_out);
      loss = loss + (output.slew_out * adjoints.at("slew_out").toTensor()).sum();
      result.insert(label + "/forward.sink_arrival", output.sink_arrival);
      loss = loss + (output.sink_arrival * adjoints.at("sink_arrival").toTensor()).sum();
      result.insert(label + "/forward.sink_slew", output.sink_slew);
      loss = loss + (output.sink_slew * adjoints.at("sink_slew").toTensor()).sum();
      result.insert(label + "/forward.sink_load", output.sink_load);
      loss = loss + (output.sink_load * adjoints.at("sink_load").toTensor()).sum();
      result.insert(label + "/forward.sink_cap", output.sink_cap);
      loss = loss + (output.sink_cap * adjoints.at("sink_cap").toTensor()).sum();
      result.insert(label + "/forward.sink_net_delay", output.sink_net_delay);
      loss = loss + (output.sink_net_delay * adjoints.at("sink_net_delay").toTensor()).sum();
      result.insert(label + "/forward.sink_net_impulse", output.sink_net_impulse);
      loss = loss + (output.sink_net_impulse * adjoints.at("sink_net_impulse").toTensor()).sum();
      const auto gradients = torch::autograd::grad({loss}, parameters, {}, false, false, true);
      result.insert(label + "/backward.resistance", gradients[0].defined() ? gradients[0] : torch::zeros_like(parameters[0]));
      result.insert(label + "/backward.node_cap", gradients[1].defined() ? gradients[1] : torch::zeros_like(parameters[1]));
      result.insert(label + "/backward.edge_cap", gradients[2].defined() ? gradients[2] : torch::zeros_like(parameters[2]));
      result.insert(label + "/backward.driver_arrival", gradients[3].defined() ? gradients[3] : torch::zeros_like(parameters[3]));
      result.insert(label + "/backward.driver_slew", gradients[4].defined() ? gradients[4] : torch::zeros_like(parameters[4]));
      result.insert(label + "/backward.activation", gradients[5].defined() ? gradients[5] : torch::zeros_like(parameters[5]));
      result.insert(label + "/backward.input_cap", gradients[6].defined() ? gradients[6] : torch::zeros_like(parameters[6]));
      result.insert(label + "/backward.delay", gradients[7].defined() ? gradients[7] : torch::zeros_like(parameters[7]));
      result.insert(label + "/backward.output_slew", gradients[8].defined() ? gradients[8] : torch::zeros_like(parameters[8]));
    }
    auto bytes_out = torch::pickle_save(result);
    std::ofstream destination(argv[2], std::ios::binary);
    destination.exceptions(std::ios::badbit | std::ios::failbit);
    destination.write(bytes_out.data(), bytes_out.size());
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
