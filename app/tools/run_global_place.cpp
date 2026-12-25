// run_global_place <workspace> <base_design_name> <out_dir> [--global-place-only]
//
// Runs native placement (global placement, legalization, detailed
// placement, write-back to the in-memory ECC design) on an ECC placement
// workspace and writes the state the Python
// baseline dump writes (dreamplace/baseline_dump.py) for
// tools/baseline/compare_global_place.py:
//   <out_dir>/gp/<iteration>.pt   pos, gamma, density_weight, objective,
//                                 overflow, lr, Nesterov state
//   <out_dir>/gp/metrics.jsonl    per-iteration metrics
//   <out_dir>/stages/{global_place,legalize,detailed_place,final}.pt
// Placer.seed_all seeds torch's default generator with params.random_seed
// before placement; this tool does the same.

#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/placer.h>

#include "workspace.h"

#include <torch/serialize.h>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

using namespace ecc_placeopt;
namespace fs = std::filesystem;

namespace {

void save(const fs::path& path, const c10::IValue& value) {
  fs::create_directories(path.parent_path());
  auto bytes = torch::pickle_save(value);
  std::ofstream(path, std::ios::binary).write(bytes.data(), bytes.size());
}

}  // namespace

int main(int argc, char** argv) {
  const bool stop_after_global_place = argc == 5 && std::string(argv[4]) == "--global-place-only";
  if (argc != 4 && !stop_after_global_place) {
    std::cerr << "usage: run_global_place <workspace> <base_design_name> <out_dir> [--global-place-only]\n";
    return 2;
  }
  std::unique_ptr<tools::Workspace> ws;
  try {
    ws = tools::load_workspace(argv[1], argv[2], /*with_gp_entry=*/false);
  } catch (const std::exception& e) {
    std::cerr << "run_global_place: " << e.what() << "\n";
    return 1;
  }
  const fs::path out = argv[3];
  ws->cfg.io.result_dir = (out / "data/pl").string();
  seed_all(ws->cfg.device.random_seed, ws->cfg.device.deterministic_flag);
  torch::set_num_threads(ws->cfg.device.num_threads);

  NonLinearPlace placer(ws->cfg, ws->db);
  fs::create_directories(out / "gp");
  std::ofstream metrics_stream(out / "gp/metrics.jsonl");
  placer.iteration_hook = [&](const EvalMetrics& m, const torch::Tensor& pos,
                              const NesterovAcceleratedGradientOptimizer& opt) {
    Params::Json record = {{"iteration", *m.iteration},
                           {"steps", {(*m.detailed_step)[0], (*m.detailed_step)[1], (*m.detailed_step)[2]}},
                           {"hpwl", m.hpwl.item<double>()},
                           {"overflow", m.overflow.item<double>()},
                           {"max_density", m.max_density.item<double>()},
                           {"objective", m.objective.item<double>()},
                           {"gamma", m.gamma.item<double>()},
                           {"density_weight", m.density_weight.item<double>()}};
    const auto timing_record = m.timing.to_json();
    if (m.nvp) record["nvp"] = *m.nvp;
    for (const auto& [name, value] : timing_record.items()) if (!value.is_null()) record[name] = value;
    metrics_stream << record.dump() << "\n";
    metrics_stream.flush();
    c10::impl::GenericDict payload(c10::StringType::get(), c10::AnyType::get());
    payload.insert("pos", pos.detach().clone());
    payload.insert("gamma", m.gamma.detach().clone());
    payload.insert("density_weight", m.density_weight.detach().clone());
    payload.insert("objective", m.objective.detach().clone());
    payload.insert("overflow", m.overflow.detach().clone());
    payload.insert("lr", opt.lr_tensor.detach().clone());
    c10::Dict<std::string, torch::Tensor> state;
    for (const auto& [name, t] : std::initializer_list<std::pair<const char*, const torch::Tensor*>>{
             {"u_k", &opt.u_k}, {"v_k", &opt.v_k}, {"g_k", &opt.g_k}, {"obj_k", &opt.obj_k}, {"a_k", &opt.a_k},
             {"alpha_k", &opt.alpha_k}, {"v_k_1", &opt.v_k_1}, {"g_k_1", &opt.g_k_1}, {"obj_k_1", &opt.obj_k_1}}) {
      if (t->defined()) state.insert(name, t->detach().clone());
    }
    payload.insert("optimizer", state);
    std::ostringstream name;
    name << std::setw(6) << std::setfill('0') << *m.iteration << ".pt";
    save(out / "gp" / name.str(), payload);
  };
  placer.stage_hook = [&](const std::string& stage_name, const torch::Tensor& pos) {
    c10::Dict<std::string, torch::Tensor> stage;
    stage.insert("pos", pos.detach().clone());
    save(out / "stages" / (stage_name + ".pt"), stage);
  };
  try {
    std::string status = "global_place_only";
    if (stop_after_global_place) {
      placer.global_place(ws->cfg, ws->db);
      placer.stage_hook("global_place", placer.pos);
    } else {
      status = placer(ws->cfg, ws->db).status;
    }
    Params::Json schedule{{"status", status}, {"diff_tdp_gate_summary", placer.diff_tdp_gate_summary.to_json()},
      {"timing_grad_balance", placer.timing_grad_balance_state ? placer.timing_grad_balance_state->to_json() : Params::Json::object()},
      {"last_timing_metrics", placer.last_timing_metrics ? placer.last_timing_metrics->to_json() : Params::Json(nullptr)},
      {"legacy_net_weight_gate_summary", placer.legacy_net_weight_gate_summary.to_json()},
      {"legacy_net_weight_summary", placer.last_legacy_net_weight_artifact.is_object() ? placer.last_legacy_net_weight_artifact : Params::Json::object()},
      {"timing_invocations", placer.model ? placer.model->invoke_timing_count : 0}};
    std::ofstream(out / "schedule.json") << schedule.dump(2) << '\n';
  } catch (const std::exception& e) {
    std::cerr << "run_global_place: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
