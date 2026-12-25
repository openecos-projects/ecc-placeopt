// Ported from tests/ops/gr_parasitics/test_spef_snapshot.py.

#include <ecc_placeopt/ops/gr_parasitics/gr_parasitics.h>

#include <zlib.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <unordered_map>

using namespace ecc_placeopt;
using namespace ecc_placeopt::ops;

namespace {

void expect_close(double value, double expected, double tolerance = 1e-10) {
  TORCH_CHECK(std::abs(value - expected) <= tolerance, value, " != ", expected);
}

template <typename F>
void expect_error(F fn, const std::string& message) {
  try {
    fn();
  } catch (const std::exception& e) {
    TORCH_CHECK(std::string(e.what()).find(message) != std::string::npos, e.what());
    return;
  }
  TORCH_CHECK(false, "Expected error containing: ", message);
}

void write_text(const std::filesystem::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary);
  TORCH_CHECK(static_cast<bool>(out), "Failed to open ", path.string());
  out << text;
}

void write_gzip(const std::filesystem::path& path, const std::string& text) {
  gzFile gz = gzopen(path.c_str(), "wb");
  TORCH_CHECK(gz != nullptr, "Failed to gzopen ", path.string());
  const int written = gzwrite(gz, text.data(), static_cast<unsigned>(text.size()));
  const int closed = gzclose(gz);
  TORCH_CHECK(written == static_cast<int>(text.size()) && closed == Z_OK, "Failed to write gzip ", path.string());
}

void check_escaping_units_and_coupling(const std::filesystem::path& dir) {
  const std::string spef_text = R"(*SPEF "IEEE 1481-1999"
*DESIGN "escape_demo"
*DIVIDER /
*DELIMITER :
*T_UNIT 1.0 NS
*C_UNIT 1.0 FF
*R_UNIT 0.001 KOHM

*NAME_MAP
*10 i_soc/gen_bank\[1\]\.u_drv
*11 i_soc/gen_bank\[1\]\.u_sink
*20 i_soc/gen_bank\[1\]\.n_victim
*21 i_soc/n_aggr
*22 clk_net

*PORTS
in_p I *C 0.0 0.0

*D_NET *20 25.0
*CONN
*I *10:Q[3] O *C 10.0 20.0 *D BUF_X2
*I *11:D[0] I *C 40.0 20.0
*N *20:1 *C 25.0 20.0
*CAP
1 *20:1 *21:2 10.0
2 *10:Q[3] 2.0
3 *20:1 8.0
4 *11:D[0] 5.0
*RES
1 *10:Q[3] *20:1 4000.0
2 *20:1 *11:D[0] 6000.0
*END

*D_NET *21 15.0
*CONN
*P in_p I *C 0.0 0.0
*I u_other:A I *C 15.0 0.0
*N *21:2 *C 8.0 0.0
*CAP
1 *21:2 *20:1 10.0
2 in_p 1.0
3 *21:2 3.0
4 u_other:A 1.0
*RES
1 in_p *21:2 2000.0
2 *21:2 u_other:A 3000.0
*END

*D_NET *22 10.0
*CONN
*P clk_i I *C 0.0 5.0
*I u_ff:CK I *C 5.0 5.0
*RES
1 clk_i u_ff:CK 1000.0
*END
)";
  const auto plain_path = dir / "design.spef";
  const auto gz_path = dir / "design.spef.gz";
  write_text(plain_path, spef_text);
  write_gzip(gz_path, spef_text);

  GRPinMapping mapping{
      {
          {"i_soc/gen_bank\\[1\\].u_drv:Q[3]", 0},
          {"i_soc/gen_bank\\[1\\].u_sink:D[0]", 1},
          {"in_p", 2},
          {"u_other:A", 3},
          {"clk_i", 4},
          {"u_ff:CK", 5},
      },
      {
          {"i_soc/gen_bank\\[1\\].n_victim", 0},
          {"i_soc/n_aggr", 1},
          {"clk_net", 2},
      },
      {0, 0, 1, 1, 2, 2},
      {0, 2, 4},
      {1, 1, 0},
  };

  auto snap_plain = prepare_spef_snapshot(plain_path, mapping, 1.0, false, torch::kFloat64);
  auto snap_gz = prepare_spef_snapshot(gz_path, mapping, 1.0, false, torch::kFloat64);
  auto snap_zero_cc = prepare_spef_snapshot(gz_path, mapping, 0.0, false, torch::kFloat64);

  TORCH_CHECK(snap_plain.filtered_net_count == 1);
  TORCH_CHECK(torch::equal(snap_plain.net_ids, torch::tensor({0, 1}, torch::kInt32)));
  TORCH_CHECK(torch::equal(snap_plain.valid_pin_ids, torch::tensor({0, 1, 2, 3}, torch::kInt64)));
  TORCH_CHECK(torch::equal(snap_plain.wire_cap, snap_gz.wire_cap));
  TORCH_CHECK(torch::equal(snap_plain.incoming_resistance, snap_gz.incoming_resistance));
  TORCH_CHECK(torch::equal(snap_plain.vertex_xy_um, snap_gz.vertex_xy_um));

  expect_close(snap_zero_cc.wire_cap.sum().item<double>(), 0.020, 1e-12);
  expect_close(snap_plain.wire_cap.sum().item<double>(), 0.040, 1e-12);
  TORCH_CHECK(snap_plain.parent.numel() == 6);

  GRParasitics op(snap_plain);
  auto pin_cap = torch::tensor(
      {0.0, 0.010, 0.0, 0.005, 0.002, 0.004},
      torch::TensorOptions().dtype(torch::kFloat64).requires_grad(true));
  auto values = op.forward(pin_cap, pin_cap, pin_cap);
  expect_close(values.loads[2][0].item<double>(), 0.035, 1e-12);
  expect_close(values.delays[2][1].item<double>(), 222.0, 1e-9);
  expect_close(values.loads[2][5].item<double>(), 0.004, 1e-12);
  expect_close(values.delays[2][5].item<double>(), 0.0, 1e-12);
  TORCH_CHECK((values.impulses[2] >= 0).all().item<bool>());

  auto loss = values.delays[2][1] + values.betas[2][1];
  auto grad = torch::autograd::grad({loss}, {pin_cap})[0];
  TORCH_CHECK(grad[1].item<double>() > 10000.0);
  expect_close(grad[4].item<double>(), 0.0, 1e-12);
  expect_close(grad[5].item<double>(), 0.0, 1e-12);
}

void check_ladder_reduction_and_loop_breaking(const std::filesystem::path& dir) {
  const auto ladder_path = dir / "ladder.spef";
  write_text(ladder_path, R"(*SPEF "IEEE 1481-1999"
*DESIGN "ladder"
*DELIMITER :
*R_UNIT 1.0 OHM
*C_UNIT 1.0 FF
*D_NET n0 10.0
*CONN
*I u0:Z O *C 0.0 0.0
*I u1:A I *C 10.0 0.0
*CAP
1 n0:w 10.0
2 u1:A 20.0
*RES
1 u0:Z n0:a 0.0
2 n0:a n0:b 20.0
3 n0:a n0:b 20.0
4 n0:a n0:w 10.0
5 n0:w n0:b 10.0
6 n0:b u1:A 30.0
*END
)");

  GRPinMapping mapping{
      {{"u0:Z", 0}, {"u1:A", 1}},
      {{"n0", 0}},
      {0, 0},
      {0},
      {1},
  };
  auto snap = prepare_spef_snapshot(ladder_path, mapping, 1.0, false, torch::kFloat64);
  TORCH_CHECK(snap.model_report["parallel_resistor_merges"] == 1);
  TORCH_CHECK(snap.model_report["series_parallel_reductions"] == 1);
  TORCH_CHECK(snap.model_report["loop_count"] == 0);

  std::unordered_map<int, int> pos_in_topo;
  for (int64_t i = 0; i < snap.topo_order.numel(); ++i) {
    pos_in_topo[snap.topo_order[i].item<int>()] = static_cast<int>(i);
  }
  TORCH_CHECK(snap.parent[snap.root_vertex[0].item<int>()].item<int>() == -1);
  for (int64_t v = 0; v < snap.parent.numel(); ++v) {
    const int p = snap.parent[v].item<int>();
    if (p >= 0) TORCH_CHECK(pos_in_topo.at(p) < pos_in_topo.at(static_cast<int>(v)));
  }

  GRParasitics op(snap);
  auto zero_cap = torch::zeros({2}, torch::kFloat64);
  auto values = op.forward(zero_cap, zero_cap, zero_cap);
  expect_close(values.loads[2][0].item<double>(), 0.030, 1e-12);
  expect_close(values.delays[2][1].item<double>(), (20.0 / 3.0) * 0.025 + 0.6, 1e-10);

  // Cyclic triangle on non-degree-2 nodes exercises Dijkstra loop breaking while preserving C.
  const auto loop_path = dir / "loop.spef";
  write_text(loop_path, R"(*SPEF "IEEE 1481-1999"
*DESIGN "loop"
*DELIMITER :
*R_UNIT 1.0 OHM
*C_UNIT 1.0 FF
*D_NET n0 30.0
*CONN
*I u0:Z O *C 0.0 0.0
*I u1:A I *C 10.0 0.0
*I u2:A I *C 0.0 10.0
*CAP
1 u0:Z 10.0
2 u1:A 10.0
3 u2:A 10.0
*RES
1 u0:Z u1:A 10.0
2 u1:A u2:A 10.0
3 u2:A u0:Z 10.0
*END
)");
  GRPinMapping tri_mapping{
      {{"u0:Z", 0}, {"u1:A", 1}, {"u2:A", 2}},
      {{"n0", 0}},
      {0, 0, 0},
      {0},
      {1},
  };
  auto loop_snap = prepare_spef_snapshot(loop_path, tri_mapping, 1.0, false, torch::kFloat64);
  TORCH_CHECK(loop_snap.model_report["loop_count"] == 1);
  expect_close(loop_snap.wire_cap.sum().item<double>(), 0.030, 1e-12);
}

void check_reconcile_lumped_cap(const std::filesystem::path& dir) {
  const std::string spef_text = R"(*SPEF "ieee 1481-1999"
*DESIGN "ord_demo"
*DESIGN_FLOW "NAME_SCOPE LOCAL" "PIN_CAP NONE"
*DIVIDER /
*DELIMITER :
*T_UNIT 1 NS
*C_UNIT 1 FF
*R_UNIT 1 OHM
*D_NET n0 20.0
*CONN
*I u0:Y O *D BUF_X1
*I u1:A I *D INV_X1
*CAP
1 n0:1 8.0
2 n0:1 aggr:1 4.0
*RES
1 u0:Y n0:1 10.0
2 n0:1 u1:A 30.0
*END
)";
  const auto spef_path = dir / "ord_omitted_pincap.spef";
  write_text(spef_path, spef_text);

  GRPinMapping mapping{
      {{"u0:Y", 0}, {"u1:A", 1}},
      {{"n0", 0}},
      {0, 0},
      {0},
      {1},
  };
  auto snap_default = prepare_spef_snapshot(spef_path, mapping, 1.0, false, torch::kFloat64);
  auto snap_reconciled = prepare_spef_snapshot(spef_path, mapping, 1.0, true, torch::kFloat64);
  auto snap_reconciled_zero_cc = prepare_spef_snapshot(spef_path, mapping, 0.0, true, torch::kFloat64);

  TORCH_CHECK(snap_default.model_report["reconcile_lumped_cap"] == false);
  TORCH_CHECK(snap_default.model_report["reconciled_net_count"] == 0);
  expect_close(snap_default.wire_cap.sum().item<double>(), 0.012, 1e-12);

  TORCH_CHECK(snap_reconciled.model_report["reconcile_lumped_cap"] == true);
  TORCH_CHECK(snap_reconciled.model_report["reconciled_net_count"] == 1);
  expect_close(snap_reconciled.model_report["reconciled_wire_cap_pf"].get<double>(), 0.008, 1e-12);
  expect_close(snap_reconciled.wire_cap.sum().item<double>(), 0.020, 1e-12);

  expect_close(snap_reconciled_zero_cc.model_report["reconciled_wire_cap_pf"].get<double>(), 0.008, 1e-12);
  expect_close(snap_reconciled_zero_cc.wire_cap.sum().item<double>(), 0.016, 1e-12);

  GRParasitics op(snap_reconciled);
  auto zero_cap = torch::zeros({2}, torch::kFloat64);
  auto values = op.forward(zero_cap, zero_cap, zero_cap);
  expect_close(values.loads[2][0].item<double>(), 0.020, 1e-12);
  expect_close(values.delays[2][1].item<double>(), 0.28, 1e-12);

  const auto pin_cap_spef = dir / "with_pin_cap.spef";
  std::string pin_cap_text = spef_text;
  const auto pos = pin_cap_text.find("\"PIN_CAP NONE\"");
  TORCH_CHECK(pos != std::string::npos);
  pin_cap_text.replace(pos, std::string("\"PIN_CAP NONE\"").size(), "\"PIN_CAP TOTAL\"");
  write_text(pin_cap_spef, pin_cap_text);
  expect_error(
      [&] { prepare_spef_snapshot(pin_cap_spef, mapping, 1.0, true, torch::kFloat64); },
      "PIN_CAP");
}

}  // namespace

int main() {
  const auto dir = std::filesystem::temp_directory_path() / ("placeopt-spef-test-" + std::to_string(getpid()));
  try {
    torch::set_num_threads(2);
    std::filesystem::create_directories(dir);
    check_escaping_units_and_coupling(dir);
    check_ladder_reduction_and_loop_breaking(dir);
    check_reconcile_lumped_cap(dir);
    std::filesystem::remove_all(dir);
    return 0;
  } catch (const std::exception& e) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::cerr << e.what() << '\n';
    return 1;
  }
}
