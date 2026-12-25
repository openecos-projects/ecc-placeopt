// eval_ops <workspace> <base_design_name> <inputs.pt> <out.pt>
//
// Builds the global-placement ops with BasicPlace and PlaceObj and evaluates
// them on the positions in inputs.pt ("<tag>.pos", "<tag>.gamma"). Writes
// forward values and gradients for tools/baseline/compare_ops.py.

#include <ecc_placeopt/ops/logsumexp_wirelength/logsumexp_wirelength.h>
#include <ecc_placeopt/ops/move_boundary/move_boundary.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/place_obj.h>

#include "workspace.h"

#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>

using namespace ecc_placeopt;

namespace {

torch::Tensor grad_of(const torch::Tensor& value, const torch::Tensor& pos) {
  return torch::autograd::grad({value}, {pos})[0];
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: eval_ops <workspace> <base_design_name> <inputs.pt> <out.pt>\n";
    return 2;
  }
  std::unique_ptr<tools::Workspace> ws;
  try {
    ws = tools::load_workspace(argv[1], argv[2], /*with_gp_entry=*/false);
  } catch (const std::exception& e) {
    std::cerr << "eval_ops: " << e.what() << "\n";
    return 1;
  }
  const PlaceOptConfig& cfg = ws->cfg;
  const MacroPlaceDB& db = ws->db;
  // BasicPlace builds pin_pos, move_boundary and hpwl; PlaceObj builds the
  // wirelength, density and overflow ops of the first GP stage.
  BasicPlace place(cfg, ws->db);
  auto& ops_ = place.op_collections;
  PlaceObj model(0.0, cfg, db, *place.data_collections, ops_, cfg.gp.stages.at(0));
  auto& d = *place.data_collections;
  // log-sum-exp is not the configured model; build it as build_logsumexp_wl does.
  ops::LogSumExpWirelength lse_op(d.conn.flat_net2pin_map, d.conn.flat_net2pin_start_map, d.conn.pin2net_map,
                                  d.conn.net_weights, d.conn.net_mask_ignore_large_degrees,
                                  d.conn.pin_mask_ignore_fixed_macros, model.gamma, "merged");
  auto& gamma = model.gamma;
  auto& pin_pos_op = *ops_.pin_pos_op;
  auto& density_op = *ops_.density_op;
  auto& overflow_op = *ops_.density_overflow_op;
  auto& move_boundary_op = *ops_.move_boundary_op;

  std::ifstream in(argv[3], std::ios::binary);
  std::vector<char> bytes((std::istreambuf_iterator<char>(in)), {});
  auto inputs = torch::pickle_load(bytes).toGenericDict();
  std::set<std::string> tags;
  for (const auto& entry : inputs) {
    const auto& key = entry.key().toStringRef();
    tags.insert(key.substr(0, key.rfind('.')));
  }

  c10::Dict<std::string, torch::Tensor> out;
  for (const auto& tag : tags) {
    const auto pos = inputs.at(tag + ".pos").toTensor().clone().requires_grad_(true);
    gamma.detach().fill_(inputs.at(tag + ".gamma").toTensor());
    out.insert(tag + ".pin_pos", pin_pos_op(pos).detach());
    out.insert(tag + ".hpwl", ops_.hpwl_op(pos));
    auto wl = ops_.wirelength_op(pos);
    out.insert(tag + ".wa", wl.detach());
    out.insert(tag + ".wa_grad", grad_of(wl, pos));
    auto lse = lse_op(pin_pos_op(pos));
    out.insert(tag + ".lse", lse.detach());
    out.insert(tag + ".lse_grad", grad_of(lse, pos));
    auto density = density_op(pos);
    out.insert(tag + ".density", density.detach());
    out.insert(tag + ".density_grad", grad_of(density, pos));
    auto [overflow, max_density] = overflow_op.forward(pos);
    out.insert(tag + ".overflow", overflow);
    out.insert(tag + ".max_density", max_density);
    auto [overflow_mode, max_density_mode] = density_op.overflow(pos);
    out.insert(tag + ".density_overflow_mode", overflow_mode);
    out.insert(tag + ".max_density_overflow_mode", max_density_mode);
    auto bounded = inputs.at(tag + ".pos").toTensor().clone();
    move_boundary_op(bounded);
    out.insert(tag + ".move_boundary", bounded);
  }
  out.insert("initial_density_map", density_op.initial_density_map);
  auto result = torch::pickle_save(out);
  std::ofstream(argv[4], std::ios::binary).write(result.data(), result.size());
  return 0;
}
