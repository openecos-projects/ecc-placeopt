// Loads the gcd baseline design through ECC-Tools' native interface (no
// Python) and checks the PlaceDB snapshot against the PyPlaceDB export of the
// same design (sizes and a few fields; tools/baseline/compare_placedb.py does
// the full field-by-field comparison).

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "PlaceoptSession.h"

namespace fs = std::filesystem;

namespace {

int fail(const char* what)
{
  std::fprintf(stderr, "placedb_gcd: %s\n", what);
  return 1;
}

// Minimal reader for the two string lists in config/db_ecc.json we need.
std::string json_string(const std::string& text, const std::string& key, std::size_t from = 0)
{
  auto k = text.find("\"" + key + "\"", from);
  auto q1 = text.find('"', text.find(':', k) + 1);
  auto q2 = text.find('"', q1 + 1);
  return k == std::string::npos ? "" : text.substr(q1 + 1, q2 - q1 - 1);
}

std::vector<std::string> json_strings(const std::string& text, const std::string& key)
{
  std::vector<std::string> out;
  auto k = text.find("\"" + key + "\"");
  auto open = text.find('[', k);
  auto close = text.find(']', open);
  for (auto q1 = text.find('"', open); q1 < close; q1 = text.find('"', text.find('"', q1 + 1) + 1)) {
    auto q2 = text.find('"', q1 + 1);
    out.push_back(text.substr(q1 + 1, q2 - q1 - 1));
  }
  return out;
}

}  // namespace

int main()
{
  const char* root_env = std::getenv("ECC_PLACEOPT_BASELINE_ROOT");
  if (!root_env || !*root_env) {
    std::fprintf(stderr, "placedb_gcd: skipped, ECC_PLACEOPT_BASELINE_ROOT is not set\n");
    return 77;
  }
  const fs::path root(root_env);
  const fs::path workspace = root / "1f1d1f73/gcd/place-placement/project/baseline";
  const fs::path config = workspace / "config/db_ecc.json";
  if (!fs::exists(config)) {
    std::fprintf(stderr, "placedb_gcd: skipped, no baseline at %s\n", workspace.c_str());
    return 77;
  }
  std::ifstream stream(config);
  const std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());

  std::vector<fs::path> lefs;
  for (const auto& lef : json_strings(text, "lef_paths")) {
    lefs.emplace_back(lef);
  }
  if (!ecc_placeopt_native::initConfig({config, "", ""}) || !ecc_placeopt_native::initTechLef(json_string(text, "tech_lef_path"))
      || !ecc_placeopt_native::initLef(lefs) || !ecc_placeopt_native::readDef(workspace / "origin/gcd_preplace.def.gz")) {
    return fail("failed to load gcd");
  }
  python_interface::PlaceDBOptions no_clk_opts;
  no_clk_opts.include_clock_nets = false;
  const auto db_no_clk = ecc_placeopt_native::buildPlaceDB(no_clk_opts);
  const auto db = ecc_placeopt_native::buildPlaceDB({});
  ecc_placeopt_native::resetData();

  // Values from the PyPlaceDB export of the same workspace (without and with clock nets).
  if (db_no_clk.num_nodes != 481 || db_no_clk.node_names.size() != 481 || db_no_clk.node_master_names.size() != 481
      || db_no_clk.pin_names.size() != 1182 || db_no_clk.net_names.size() != 344 || db_no_clk.rows.size() != 31) {
    std::fprintf(stderr, "no-clk sizes: nodes=%d pins=%zu nets=%zu rows=%zu\n", db_no_clk.num_nodes,
                 db_no_clk.pin_names.size(), db_no_clk.net_names.size(), db_no_clk.rows.size());
    return fail("unexpected no-clock sizes");
  }
  if (db.num_nodes != 481 || db.node_names.size() != 481 || db.node_master_names.size() != 481
      || db.net_names.size() < db_no_clk.net_names.size() + db.clock_net_names.size() || db.rows.size() != 31) {
    std::fprintf(stderr, "sizes: nodes=%d pins=%zu nets=%zu rows=%zu\n", db.num_nodes, db.pin_names.size(), db.net_names.size(),
                 db.rows.size());
    return fail("unexpected sizes");
  }
  if (db.flat_net2pin_start_map.size() != db.net_names.size() + 1
      || db.flat_net2pin_start_map.back() != static_cast<int32_t>(db.pin_names.size())
      || db.flat_node2pin_start_map.size() != db.node_names.size() + 1) {
    return fail("inconsistent CSR maps");
  }
  if (db.xl != 2000 || db.yl != 2000 || db.row_height != 1400 || db.site_width != 200 || db.dbu != 1000) {
    std::fprintf(stderr, "core (%d,%d) row_height=%d site_width=%d dbu=%d\n", db.xl, db.yl, db.row_height, db.site_width, db.dbu);
    return fail("unexpected layout");
  }
  return 0;
}
