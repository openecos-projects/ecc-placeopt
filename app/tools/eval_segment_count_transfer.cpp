// Replay packed CPU transfer tensors against the reference kernel without Python.
#include <ecc_placeopt/ops/net_subgraph_timing/segment_count_transfer.h>
#include <torch/serialize.h>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) { std::cerr << "usage: eval_segment_count_transfer <inputs.pt> <outputs.pt>\n"; return 2; }
  try {
    using namespace ecc_placeopt::ops;
    std::ifstream stream(argv[1], std::ios::binary);
    TORCH_CHECK(stream, "cannot open transfer fixture");
    std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
    const auto fixtures = torch::pickle_load(bytes).toGenericDict();
    c10::Dict<std::string, torch::Tensor> outputs;
    for (const auto& entry : fixtures) {
      const std::string label = entry.key().toStringRef();
      const auto fixture = entry.value().toGenericDict();
      const auto input_tensors = fixture.at("input").toGenericDict();
      const auto gradients = fixture.at("adjoints").toGenericDict();
      SegmentTransferInput input;
      input.net_topo_start = input_tensors.at("net_topo_start").toTensor();
      input.flat_topo_node_id = input_tensors.at("flat_topo_node_id").toTensor();
      input.edge_start = input_tensors.at("edge_start").toTensor();
      input.edge_parent_compact_id = input_tensors.at("edge_parent_compact_id").toTensor();
      input.edge_child_compact_id = input_tensors.at("edge_child_compact_id").toTensor();
      input.edge_resistance = input_tensors.at("edge_resistance").toTensor();
      input.edge_capacitance = input_tensors.at("edge_capacitance").toTensor();
      input.node_capacitance = input_tensors.at("node_capacitance").toTensor();
      input.edge_to_segment_id = input_tensors.at("edge_to_segment_id").toTensor();
      input.driver_arrival = input_tensors.at("driver_arrival").toTensor();
      input.driver_slew = input_tensors.at("driver_slew").toTensor();
      input.z_value = input_tensors.at("z_value").toTensor();
      input.bsu_index = input_tensors.at("bsu_index").toTensor();
      input.load_input_cap = input_tensors.at("load_input_cap").toTensor();
      input.buffer_input_cap_by_size = input_tensors.at("buffer_input_cap_by_size").toTensor();
      input.buffer_slew_axis = input_tensors.at("buffer_slew_axis").toTensor();
      input.buffer_load_axis = input_tensors.at("buffer_load_axis").toTensor();
      input.buffer_delay_lut = input_tensors.at("buffer_delay_lut").toTensor();
      input.buffer_output_slew_lut = input_tensors.at("buffer_output_slew_lut").toTensor();
      input.parent_cap_fraction = input_tensors.at("parent_cap_fraction").toTensor();
      input.child_cap_fraction = input_tensors.at("child_cap_fraction").toTensor();
      input.segment_sub_resistance_fraction = input_tensors.at("segment_sub_resistance_fraction").toTensor();
      input.segment_retained_upstream_cap = input_tensors.at("segment_retained_upstream_cap").toTensor();
      input.sink_node_id = input_tensors.at("sink_node_id").toTensor();
      input.sink_net_index = input_tensors.at("sink_net_index").toTensor();
      input.sink_node_compact_id = input_tensors.at("sink_node_compact_id").toTensor();
      input.buffer_slew_limits = input_tensors.at("buffer_slew_limits").toTensor();
      input.buffer_cap_limits = input_tensors.at("buffer_cap_limits").toTensor();
      input.count_gradient_enabled = fixture.at("count_gradient_enabled").toBool();
      SegmentTransferAdjoints adjoints;
      adjoints.grad_segment_delay = gradients.at("grad_segment_delay").toTensor();
      adjoints.grad_segment_output_slew = gradients.at("grad_segment_output_slew").toTensor();
      adjoints.grad_segment_upstream_cap = gradients.at("grad_segment_upstream_cap").toTensor();
      adjoints.grad_sink_arrival = gradients.at("grad_sink_arrival").toTensor();
      adjoints.grad_sink_slew = gradients.at("grad_sink_slew").toTensor();
      adjoints.grad_sink_load = gradients.at("grad_sink_load").toTensor();
      adjoints.grad_buffer_slew_violation = gradients.at("grad_buffer_slew_violation").toTensor();
      adjoints.grad_buffer_cap_violation = gradients.at("grad_buffer_cap_violation").toTensor();
      auto differentiable = input;
      std::vector<std::pair<std::string, torch::Tensor*>> leaves{
          {"grad_z", &differentiable.z_value}, {"grad_bsu", &differentiable.bsu_index},
          {"grad_driver_arrival", &differentiable.driver_arrival},
          {"grad_driver_slew", &differentiable.driver_slew},
          {"grad_edge_resistance", &differentiable.edge_resistance},
          {"grad_edge_capacitance", &differentiable.edge_capacitance},
          {"grad_node_capacitance", &differentiable.node_capacitance},
          {"grad_load_input_cap", &differentiable.load_input_cap}};
      std::vector<torch::Tensor> parameters;
      for (auto& [name, tensor] : leaves) {
        *tensor = tensor->detach().clone().requires_grad_(true);
        parameters.push_back(*tensor);
      }
      const auto automatic = segment_count_transfer_apply(differentiable);
      const auto& a = automatic.values;
      auto loss = (a.segment_delay * adjoints.grad_segment_delay).sum()
          + (a.segment_output_slew * adjoints.grad_segment_output_slew).sum()
          + (a.segment_upstream_visible_input_cap * adjoints.grad_segment_upstream_cap).sum()
          + (a.sink_arrival * adjoints.grad_sink_arrival).sum()
          + (a.sink_slew * adjoints.grad_sink_slew).sum()
          + (a.sink_load * adjoints.grad_sink_load).sum()
          + (a.buffer_slew_violation * adjoints.grad_buffer_slew_violation).sum()
          + (a.buffer_cap_violation * adjoints.grad_buffer_cap_violation).sum()
          + (automatic.driver_net_cap * gradients.at("grad_driver_net_cap").toTensor()).sum();
      const auto automatic_grads = torch::autograd::grad({loss}, parameters, {}, false, false, true);
      for (size_t index = 0; index < leaves.size(); ++index) {
        outputs.insert(label + "/autograd." + leaves[index].first,
            automatic_grads[index].defined() ? automatic_grads[index] : torch::zeros_like(parameters[index]));
      }
      const auto state = segment_count_transfer_forward(input);
      auto root_input = input;
      const auto roots = input.net_topo_start.slice(0, 0, input.net_topo_start.numel() - 1).to(torch::kLong);
      root_input.sink_node_compact_id = torch::cat({input.sink_node_compact_id, roots});
      adjoints.grad_sink_load = torch::cat({adjoints.grad_sink_load, gradients.at("grad_driver_net_cap").toTensor()});
      const auto root_zeros = torch::zeros({roots.numel()}, input.node_capacitance.options());
      adjoints.grad_sink_arrival = torch::cat({adjoints.grad_sink_arrival, root_zeros});
      adjoints.grad_sink_slew = torch::cat({adjoints.grad_sink_slew, root_zeros});
      const auto vjp = segment_count_transfer_backward(root_input, state, adjoints);
      outputs.insert(label + "/forward.driver_net_cap", state.node_load.index_select(0, roots));
      if (state.buffer_cap_violation.defined()) outputs.insert(label + "/forward.buffer_cap_violation", state.buffer_cap_violation);
      if (state.buffer_slew_violation.defined()) outputs.insert(label + "/forward.buffer_slew_violation", state.buffer_slew_violation);
      if (state.effective_node_cap.defined()) outputs.insert(label + "/forward.effective_node_cap", state.effective_node_cap);
      if (state.node_arrival.defined()) outputs.insert(label + "/forward.node_arrival", state.node_arrival);
      if (state.node_load.defined()) outputs.insert(label + "/forward.node_load", state.node_load);
      if (state.node_slew.defined()) outputs.insert(label + "/forward.node_slew", state.node_slew);
      if (state.segment_delay.defined()) outputs.insert(label + "/forward.segment_delay", state.segment_delay);
      if (state.segment_output_slew.defined()) outputs.insert(label + "/forward.segment_output_slew", state.segment_output_slew);
      if (state.segment_upstream_visible_input_cap.defined()) outputs.insert(label + "/forward.segment_upstream_visible_input_cap", state.segment_upstream_visible_input_cap);
      if (state.sink_arrival.defined()) outputs.insert(label + "/forward.sink_arrival", state.sink_arrival);
      if (state.sink_load.defined()) outputs.insert(label + "/forward.sink_load", state.sink_load);
      if (state.sink_net_index.defined()) outputs.insert(label + "/forward.sink_net_index", state.sink_net_index);
      if (state.sink_node_id.defined()) outputs.insert(label + "/forward.sink_node_id", state.sink_node_id);
      if (state.sink_slew.defined()) outputs.insert(label + "/forward.sink_slew", state.sink_slew);
      outputs.insert(label + "/backward.grad_bsu", vjp.grad_bsu);
      outputs.insert(label + "/backward.grad_driver_arrival", vjp.grad_driver_arrival);
      outputs.insert(label + "/backward.grad_driver_slew", vjp.grad_driver_slew);
      outputs.insert(label + "/backward.grad_edge_capacitance", vjp.grad_edge_capacitance);
      outputs.insert(label + "/backward.grad_edge_resistance", vjp.grad_edge_resistance);
      outputs.insert(label + "/backward.grad_load_input_cap", vjp.grad_load_input_cap);
      outputs.insert(label + "/backward.grad_node_capacitance", vjp.grad_node_capacitance);
      outputs.insert(label + "/backward.grad_z", vjp.grad_z);
    }
    auto result = torch::pickle_save(outputs);
    std::ofstream target(argv[2], std::ios::binary);
    target.exceptions(std::ios::failbit | std::ios::badbit);
    target.write(result.data(), result.size());
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
