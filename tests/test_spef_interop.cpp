// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

#include "spef_tree.h"

namespace {
void check(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}
}  // namespace

int main() {
  namespace fs = std::filesystem;
  const auto file = fs::temp_directory_path() /
                    ("ecc_spef_interop_" + std::to_string(getpid()) + ".spef");
  try {
    const std::string header =
        "*SPEF \"IEEE 1481-1999\"\n*DIVIDER /\n*DELIMITER :\n*BUS_DELIMITER []\n"
        "*T_UNIT 1 PS\n*C_UNIT 1 FF\n*R_UNIT 1 KOHM\n*L_UNIT 1 HENRY\n";
    auto write = [&](const std::string& text) {
      std::ofstream stream(file);
      stream << header << text;
      check(stream.good(), "cannot write test SPEF");
    };
    // Each *I record includes a cell type, even the first record (a sink).
    // The two decimal values expose an actual one-ulp rounding difference
    // when scaling before converting to float instead of after.
    write("*D_NET n 0.0402367\n*CONN\n*I u2:A I *D BUF\n*I u1:Y O *D BUF\n"
          "*CAP\n1 u2:A 0.0402367\n*RES\n1 u2:A u1:Y 0.0649578\n*END\n");
    auto read = [&](bool use_opensta) {
      gr_parasitics::SpefReadOptions options;
      options.opensta_units = use_opensta;
      return gr_parasitics::prepareSpefTree(file.string(), {{"u1:Y", 0}, {"u2:A", 1}},
                                            {{"n", 0}}, {0, 0}, {-1}, {1}, 1.0, false, options);
    };
    const auto native = read(true);
    const auto other = read(false);
    check(native.net_ids.size() == 1 && native.root_vertex.at(0) == native.pin_to_vertex.at(0),
          "a *D cell annotation on a sink must not select the driver");
    const auto sink = native.pin_to_vertex.at(1);
    check(static_cast<float>(native.wire_cap.at(sink) * 1e-12) == 0.0402367f * 1e-15f &&
              static_cast<float>(native.incoming_resistance.at(sink)) == 0.0649578f * 1e3f,
          "OpenSTA must round the value and the SI unit before multiplying");
    check(std::abs(other.wire_cap.at(sink) - 0.0402367e-3) < 1e-17 &&
              std::abs(other.incoming_resistance.at(sink) - 64.9578) < 1e-10,
          "the default SPEF reader must retain double precision");

    const std::vector<int32_t> unique{1}, ambiguous{-2};
    auto read_port = [&](const std::vector<int32_t>& ports) {
      gr_parasitics::SpefReadOptions options;
      options.unique_net_ports = ports;
      return gr_parasitics::prepareSpefTree(file.string(), {{"u1:Y", 0}, {"port", 1}},
                                            {{"n", 0}}, {0, 0}, {0}, {1}, 1.0, false, options);
    };
    auto check_port = [&](const std::string& port, const std::vector<int32_t>& ports,
                          bool expected) {
      write("*D_NET n 5\n*CONN\n*I u1:Y O\n*P " + port +
            "\n*CAP\n1 n 5\n*RES\n1 n u1:Y 0.02\n*END\n");
      const auto result = read_port(ports);
      check(result.net_ids.size() == size_t(expected) &&
                result.net_named_port_count == int(expected),
            "net-name alias must be a direction-compatible unique top-level port");
    };
    check_port("n O", unique, true);
    check_port("n O", ambiguous, false);
    check_port("n I", unique, false);
    fs::remove(file);
    return 0;
  } catch (const std::exception& e) {
    fs::remove(file);
    std::cerr << e.what() << '\n';
    return 1;
  }
}
