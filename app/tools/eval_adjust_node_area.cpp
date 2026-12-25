// eval_adjust_node_area <inputs.pt> <outputs.pt>
//
// Runs ops::AdjustNodeArea on the tensors and options of inputs.pt (written
// by tools/baseline/compare_adjust_node_area.py) and writes the updated
// tensors and flags.

#include <ecc_placeopt/ops/adjust_node_area/adjust_node_area.h>

#include <torch/serialize.h>

#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: eval_adjust_node_area <inputs.pt> <outputs.pt>\n";
    return 2;
  }
  try {
    using namespace ecc_placeopt;
    std::ifstream in(argv[1], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), {});
    auto input = torch::pickle_load(bytes).toGenericDict();
    auto t = [&](const char* name) { return input.at(name).toTensor(); };
    auto f = [&](const char* name) { return input.at(name).toDouble(); };
    auto i = [&](const char* name) { return input.at(name).toInt(); };
    ops::AdjustNodeArea::Options o;
    o.flat_node2pin_map = t("flat_node2pin_map");
    o.flat_node2pin_start_map = t("flat_node2pin_start_map");
    o.pin_weights = t("pin_weights");
    o.xl = f("xl"); o.yl = f("yl"); o.xh = f("xh"); o.yh = f("yh");
    o.num_movable_nodes = i("num_movable_nodes");
    o.num_filler_nodes = i("num_filler_nodes");
    o.route_num_bins_x = o.pin_num_bins_x = i("num_bins_x");
    o.route_num_bins_y = o.pin_num_bins_y = i("num_bins_y");
    o.total_place_area = f("total_place_area");
    o.total_whitespace_area = f("total_whitespace_area");
    o.max_route_opt_adjust_rate = f("max_route_opt_adjust_rate");
    o.route_opt_adjust_exponent = f("route_opt_adjust_exponent");
    o.max_pin_opt_adjust_rate = f("max_pin_opt_adjust_rate");
    o.inflation_area_budget_ratio = f("inflation_area_budget_ratio");
    o.area_adjust_stop_ratio = f("area_adjust_stop_ratio");
    o.route_area_adjust_stop_ratio = f("route_area_adjust_stop_ratio");
    o.pin_area_adjust_stop_ratio = f("pin_area_adjust_stop_ratio");
    o.unit_pin_capacity = f("unit_pin_capacity");
    o.inflation_filler_consumption_mode = input.at("inflation_filler_consumption_mode").toStringRef();
    ops::AdjustNodeArea op(o);
    auto pos = t("pos").clone(), sx = t("node_size_x").clone(), sy = t("node_size_y").clone();
    auto px = t("pin_offset_x").clone(), py = t("pin_offset_y").clone(), density = t("target_density").clone();
    auto [area, route, pin] = op.forward(pos, sx, sy, px, py, density, t("route_utilization_map"), torch::Tensor());
    c10::Dict<std::string, torch::Tensor> out;
    out.insert("pos", pos); out.insert("node_size_x", sx); out.insert("node_size_y", sy);
    out.insert("pin_offset_x", px); out.insert("pin_offset_y", py); out.insert("target_density", density);
    out.insert("flags", torch::tensor(std::vector<int64_t>{area, route, pin}));
    auto data = torch::pickle_save(out);
    std::ofstream(argv[2], std::ios::binary).write(data.data(), data.size());
  } catch (const std::exception& e) {
    std::cerr << "eval_adjust_node_area: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
