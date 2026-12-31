#include <ecc_placeopt/flows/gr_sizing.h>
#include <ecc_placeopt/ops/gr_parasitics/gr_parasitics.h>
#include <ecc_placeopt/sha256.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>

using namespace ecc_placeopt;
using namespace ecc_placeopt::ops;

namespace {
void close(double value, double expected, double tolerance = 1e-10) {
  TORCH_CHECK(std::abs(value - expected) <= tolerance, value, " != ", expected);
}
template <typename F> void fails(F function, const std::string& message) {
  try { function(); } catch (const std::exception& e) {
    TORCH_CHECK(std::string(e.what()).find(message) != std::string::npos, e.what());
    return;
  }
  TORCH_CHECK(false, "Expected error: ", message);
}
XplaceTimingRoutePack route() {
  XplaceTimingRoutePack r;
  r.layer_names = {"M1", "M2"}; r.dbu_per_micron = 1000;
  r.net_names = {"signal", "clock"}; r.net_status = {0, 4};
  r.vertex_net = {0, 0}; r.vertex_layer = {1, 1};
  r.vertex_x_dbu = {0, 10000}; r.vertex_y_dbu = {0, 0};
  r.edge_from = {0}; r.edge_to = {1}; r.edge_kind = {0};
  r.net_vertex_start = {0, 2, 2}; r.net_edge_start = {0, 1, 1};
  r.pin_names = {"sink:A", "driver:Y", "clk"};
  r.pin_net = {0, 0, 1}; r.pin_is_driver = {0, 1, 1};
  r.pin_vertex = {1, 0, -1}; r.pin_access_layer = r.pin_physical_layer = {1, 1, -1};
  r.pin_x_dbu = {10000, 0, 0}; r.pin_y_dbu = {0, 0, 0};
  return r;
}
GRPinMapping mapping() {
  return {{{"sink:A", 0}, {"driver:Y", 1}, {"clk", 2}}, {{"signal", 0}, {"clock", 1}},
           {0, 0, 1}, {1, 2}, {1, 1}};
}
void check(const GRRCParameters& rc, torch::ScalarType dtype) {
  auto r = route();
  auto tree = prepare_gr_snapshot(r, rc, mapping(), dtype);
  TORCH_CHECK(tree.parent.numel() == 4 && tree.filtered_net_count == 1);
  TORCH_CHECK(tree.pin_to_vertex.scalar_type() == torch::kInt64 && tree.parent.scalar_type() == torch::kInt32);
  TORCH_CHECK(tree.root_vertex.item<int>() == tree.pin_to_vertex[1].item<int64_t>());
  close(tree.wire_cap.sum().item<double>(), .04, 1e-7);
  auto caps = torch::tensor({.01, 0., .003}, torch::TensorOptions().dtype(dtype).requires_grad(true));
  GRParasitics op(tree);
  auto values = op.forward(caps, caps * 1.2, caps * .8);
  close(values.delays[0][0].item<double>(), .6, 1e-6);
  close(values.delays[1][0].item<double>(), .64, 1e-6);
  close(values.loads[0][1].item<double>(), .05, 1e-7);
  close(values.loads[0][2].item<double>(), .003, 1e-7);
  close(values.delays[0][2].item<double>(), 0.);
  auto grad = torch::autograd::grad({values.delays[0][0]}, {caps}, {}, true)[0];
  close(grad[0].item<double>(), 20.); close(grad[1].item<double>(), 0.); close(grad[2].item<double>(), 0.);
  // Independently perturb each live load and compare the delay derivative.
  for (int pin : {0, 1}) {
    auto plus = caps.detach().clone(); plus[pin] += .0001;
    auto delta = (op.forward(plus, plus, plus).delays[0][0] - values.delays[0][0].detach()).item<double>() / .0001;
    close(delta, grad[pin].item<double>(), dtype == torch::kFloat32 ? .003 : 1e-9);
  }
  auto order = torch::tensor({2, 0, 1}, torch::kLong);
  GRParasitics remapped(tree.remap_pins(order));
  auto permuted = caps.index_select(0, order);
  auto reordered = remapped.forward(permuted, permuted, permuted);
  TORCH_CHECK(torch::equal(reordered.delays[0], values.delays[0].index_select(0, order)));
  r.pin_vertex[0] = -1;
  auto incomplete = prepare_gr_snapshot(r, rc, mapping(), dtype);
  TORCH_CHECK(incomplete.valid_pin_ids.numel() == 0);
  TORCH_CHECK(incomplete.model_report["filtered_missing_pin_access_net_count"] == 2);
  r = route(); r.pin_physical_layer[0] = 0;
  auto attachment = prepare_gr_snapshot(r, rc, mapping(), dtype);
  TORCH_CHECK(attachment.model_report["attachment_via_count"] == 1);
  auto broken = rc; broken.via_resistance[0] = std::nan("");
  fails([&] { prepare_gr_snapshot(r, broken, mapping(), dtype); }, "missing/ambiguous access via resistance");
  // A routed square has a cycle. Its entire wire C must survive tree reduction.
  r = route();
  r.vertex_net = {0,0,0,0}; r.vertex_layer = {1,1,1,1};
  r.vertex_x_dbu = {0,10000,10000,0}; r.vertex_y_dbu = {0,0,10000,10000};
  r.edge_from = {0,1,2,3}; r.edge_to = {1,2,3,0}; r.edge_kind = {0,0,0,0};
  r.net_vertex_start = {0,4,4}; r.net_edge_start = {0,4,4};
  auto loop = prepare_gr_snapshot(r, rc, mapping(), dtype);
  auto repeat = prepare_gr_snapshot(r, rc, mapping(), dtype);
  TORCH_CHECK(loop.model_report["loop_count"] == 1 && torch::equal(loop.parent, repeat.parent));
  close(loop.wire_cap.sum().item<double>(), .16, 1e-7);
  // Output-enabled INOUT pad: LEF routing does not mark pin_is_driver, but PyDB timing driver identifies it.
  r = route();
  r.pin_is_driver = {0, 0, 1};
  auto inout_tree = prepare_gr_snapshot(r, rc, mapping(), dtype);
  TORCH_CHECK(inout_tree.valid_pin_ids.numel() == 2);

  // Bidirectional top-level INOUT driver conflict (commit 0ea83b9e):
  // PlaceDB marks top-level port "io_bus" as driver while native GR marks internal "u_tri:Y".
  {
    XplaceTimingRoutePack pack;
    pack.net_names = {"io_bus", "sig_ok"};
    pack.pin_names = {"io_bus", "u_tri:Y", "u_drv:Y", "u_snk:A"};
    pack.pin_net = {0, 0, 1, 1};
    pack.pin_is_driver = {0, 1, 1, 0};
    GRPinMapping map;
    map.net_names = {{"io_bus", 0}, {"sig_ok", 1}};
    map.pin_names = {{"io_bus", 0}, {"u_tri:Y", 1}, {"u_drv:Y", 2}, {"u_snk:A", 3}};
    map.pin_net = {0, 0, 1, 1};
    map.driver_pin = {0, 2};
    map.eligible_nets = {1, 1};
    const auto excluded = flows::exclude_bidirectional_inout_driver_conflicts(pack, map);
    TORCH_CHECK(excluded.size() == 1 && excluded[0] == "io_bus");
    TORCH_CHECK(map.eligible_nets[0] == 0 && map.eligible_nets[1] == 1);
  }
}
}  // namespace

int main() {
  const auto file = std::filesystem::temp_directory_path() / ("placeopt-gr-rc-" + std::to_string(getpid()) + ".lef");
  try {
    torch::set_num_threads(2);
    Sha256 hash; hash.update("abc");
    TORCH_CHECK(hash.digest() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    std::ofstream(file) << R"(LAYER M1
  TYPE ROUTING ;
  WIDTH 0.2 ;
  RESISTANCE RPERSQ 0.2 ;
  CAPACITANCE CPERSQDIST 0.005 ;
  EDGECAPACITANCE 0.0005 ;
END M1
LAYER m2
  TYPE ROUTING ;
  MINWIDTH 0.15 ; # WIDTH 0.15 ;
  // WIDTH 0.1 ;
  WIDTH 0.2 ;
  RESISTANCE RPERSQ 0.4 ;
  CAPACITANCE CPERSQDIST 0.01 ;
  EDGECAPACITANCE 0.001 ;
END m2
VIA V12 DEFAULT
  RESISTANCE 2.5 ;
  LAYER M1 ;
  LAYER CUT ;
  LAYER M2 ;
END V12
)";
    auto rc = GRRCParameters::from_lefs({file.string()}, {"M1", "M2"});
    close(rc.drawn_width_um[1], .2);
    close(rc.resistance_per_um[1], 2.); close(rc.capacitance_per_um[1], .004); close(rc.via_resistance[0], 2.5);
    for (auto dtype : {torch::kFloat32, torch::kFloat64}) check(rc, dtype);
    // Explicit float64 construction must not round the immutable double RC
    // arrays through LibTorch's default float32 tensor dtype.
    rc.resistance_per_um[1] = 1.2345678912345;
    rc.capacitance_per_um[1] = .0045678912345;
    GRParasitics precise(prepare_gr_snapshot(route(), rc, mapping(), torch::kFloat64));
    auto caps = torch::tensor({.01, 0., .003}, torch::kFloat64);
    close(precise.forward(caps, caps, caps).delays[0][0].item<double>(),
          12.345678912345 * (.01 + .045678912345 / 2), 1e-12);
    std::filesystem::remove(file);
  } catch (const std::exception& e) {
    std::filesystem::remove(file);
    std::cerr << e.what() << '\n';
    return 1;
  }
}
