// eval_gpugr <request.json> <outputs.pt>
//
// Runs the native Xplace GPUGR (ops/gpugr/xplace_router) on the DEF/LEFs of
// request.json and writes the map planes plus a JSON metric sidecar, for
// tools/baseline/compare_gpugr.py.

#include <ecc_placeopt/ops/gpugr/xplace_router.h>

#include <nlohmann/json.hpp>
#include <torch/serialize.h>

#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: eval_gpugr <request.json> <outputs.pt>\n";
    return 2;
  }
  try {
    using namespace ecc_placeopt;
    auto json = nlohmann::json::parse(std::ifstream(argv[1]));
    ops::XplaceRouteRequest request;
    request.def_path = json.at("def");
    request.lefs = json.at("lefs").get<std::vector<std::string>>();
    request.powv_path = json.at("powv");
    request.post_path = json.at("post");
    request.threads = json.at("threads");
    request.route_xsize = json.at("route_xsize");
    request.route_ysize = json.at("route_ysize");
    request.rrr_iters = json.at("rrr_iters");
    request.backend = json.at("backend");
    request.bottom_routing_layer = json.at("bottom_routing_layer");
    request.top_routing_layer = json.at("top_routing_layer");
    request.clock_net_names = json.at("clock_net_names").get<std::vector<std::string>>();
    auto result = ops::run_xplace_gpugr(request, json.value("skip_m1_route", true));
    c10::Dict<std::string, torch::Tensor> out;
    result.maps.for_each_named_tensor([&](const char* name, const torch::Tensor& value) { out.insert(name, value); });
    auto bytes = torch::pickle_save(out);
    std::ofstream(argv[2], std::ios::binary).write(bytes.data(), bytes.size());
    nlohmann::json metrics = {{"num_ovfl_nets", result.num_ovfl_nets}, {"gr_wirelength", result.gr_wirelength},
                              {"gr_num_vias", result.gr_num_vias}, {"gr_est_shorts", result.gr_est_shorts},
                              {"routing_layer_range", {result.routing_layer_range.first, result.routing_layer_range.second}},
                              {"routing_layer_names", result.routing_layer_names}};
    std::ofstream(std::string(argv[2]) + ".json") << metrics.dump(2) << "\n";
  } catch (const std::exception& e) {
    std::cerr << "eval_gpugr: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
