// eval_action_tables <workspace> <case> <dreamplace config> <outputs.pt>
//
// Builds the quad candidate table and the action arc tables (runtime arcs,
// timing checks, constraints) on a diff_sizing workspace, with the
// inst_cell_id of the loaded design, for tools/baseline/compare_action_tables.py.

#include "workspace.h"

#include <ecc_placeopt/ops/discrete_gradient_topk/action_tables.h>

#include <torch/serialize.h>
#include <torch/cuda.h>

#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
  const bool check_cuda = argc == 6 && std::string(argv[5]) == "--check-cuda-selection";
  if (argc != 5 && !check_cuda) {
    std::cerr << "usage: eval_action_tables <workspace> <case> <dreamplace config> <outputs.pt> [--check-cuda-selection]\n";
    return 2;
  }
  try {
    using namespace ecc_placeopt;
    auto ws = tools::load_workspace(argv[1], argv[2], true, argv[3]);
    auto& d = *ws->data;
    const auto candidates = ops::build_quad_candidate_table(d.sizing.flat_libcell_info, d.sizing.flat_libcell_leakage);
    c10::Dict<std::string, torch::Tensor> out;
    out.insert("candidates", candidates.target_cell_ids);
    // timing_sizing_action "up" for the default diff_sizing flow
    const auto masked = candidates.with_action_mask({true, false, false, false});
    Params::Json summary = Params::Json::object();
    if (check_cuda) {
      TORCH_CHECK(torch::cuda::is_available(), "CUDA selection check requires a CUDA device");
      const auto count = d.sizing.inst_cell_id.numel();
      const auto cpu = torch::TensorOptions().dtype(torch::kFloat32);
      auto scores = -(torch::arange(count, torch::kLong).remainder(7).to(cpu) + 1).unsqueeze(1).repeat({1, 4});
      auto valid = torch::ones_like(scores, scores.options().dtype(torch::kBool));
      auto blocked = torch::arange(count, torch::kLong).remainder(3) == 0;
      auto size = torch::zeros({count}, cpu), vt = torch::zeros({count, 3}, cpu);
      auto device_data = d;
      device_data.to_device_(torch::kCUDA);
      for (std::optional<double> budget : {std::optional<double>{}, std::optional<double>{0.},
                                          std::optional<double>{1.}, std::optional<double>{40.}, std::optional<double>{100.}}) {
        const auto reference = ops::apply_quad_gradient_from_action_scores(scores, valid, d, size, vt, candidates,
            budget, blocked, 20., 20., 20.);
        for (bool resident : {false, true}) {
          const auto actual = ops::apply_quad_gradient_from_action_scores(scores.cuda(), valid.cuda(), resident ? device_data : d,
              resident ? size.cuda() : size, resident ? vt.cuda() : vt, candidates, budget, blocked.cuda(), 20., 20., 20.);
          TORCH_CHECK(actual.applied_instance_ids == reference.applied_instance_ids
              && actual.applied_cell_ids == reference.applied_cell_ids, "quad CUDA tie/budget/backfill changed selected cells");
          TORCH_CHECK(torch::allclose(actual.next_size.cpu(), reference.next_size)
              && torch::allclose(actual.next_vt.cpu(), reference.next_vt), "quad CUDA state update mismatch");
          TORCH_CHECK(actual.next_size.is_cuda() == resident && actual.next_vt.is_cuda() == resident);
        }
      }
      summary["cuda_selection_check"] = {{"passed", true}, {"instances", count},
          {"scenarios", 10}, {"coverage", "stable ties, shared/per-direction budgets, blocked backfill, CPU/CUDA placement state"}};
    }
    for (const auto& [kind, arcs] : std::initializer_list<std::pair<const char*, torch::Tensor>>{
             {"runtime", d.timing.flat_inst_arcs_by_level},
             {"check", d.timing.endpoints_timing_check_arcs},
             {"constraint", d.timing.endpoints_constraint_arcs}}) {
      for (const auto& [mask_name, table_in] : std::initializer_list<std::pair<const char*, const ops::QuadCandidateTable*>>{
               {"quad", &candidates}, {"up", &masked}}) {
        ops::ActionArcCache cache;
        const auto table = ops::build_action_arc_table(d, *table_in, d.flat_lib_pin_names, cache, arcs);
        const std::string tag = std::string(kind) + "." + mask_name;
        out.insert(tag + ".target_arc_ids", table.target_arc_ids);
        out.insert(tag + ".target_senses", table.target_senses);
        out.insert(tag + ".valid_arcs", table.valid_arcs);
        out.insert(tag + ".inst_ids", table.inst_ids);
        out.insert(tag + ".target_cell_ids", table.target_cell_ids);
        out.insert(tag + ".valid_instances", table.valid_instances);
        Params::Json actions = Params::Json::object();
        for (const auto& [name, s] : table.actions) {
          actions[name] = {{"valid_arc_count", s.valid_arc_count}, {"active_arc_count", s.active_arc_count},
                           {"valid_instance_count", s.valid_instance_count}, {"mapped_arc_count", s.mapped_arc_count},
                           {"sizeable_instance_count", s.sizeable_instance_count}, {"failures", s.failures}};
        }
        summary[tag] = {{"num_instances", table.num_instances}, {"num_arcs", table.num_arcs},
                        {"pin_identity_checked", table.pin_identity_checked},
                        {"pin_identity_unavailable_reason",
                         table.pin_identity_unavailable_reason.empty() ? Params::Json(nullptr) : Params::Json(table.pin_identity_unavailable_reason)},
                        {"actions", actions}};
      }
    }
    auto bytes = torch::pickle_save(out);
    std::ofstream(argv[4], std::ios::binary).write(bytes.data(), bytes.size());
    std::ofstream(std::string(argv[4]) + ".json") << summary.dump(2) << "\n";
  } catch (const std::exception& e) {
    std::cerr << "eval_action_tables: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
