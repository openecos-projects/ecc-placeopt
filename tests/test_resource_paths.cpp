#include <ecc_placeopt/ops/rmst_wl/rmst_wl.h>
#include <ecc_placeopt/resource_paths.h>
#include <ecc_placeopt/sha256.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

namespace {

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <typename Fn>
void check_throws(Fn&& fn, const std::string& msg) {
  bool threw = false;
  try {
    fn();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  check(threw, msg);
}

void write_dummy_file(const fs::path& p, const std::string& content) {
  fs::create_directories(p.parent_path());
  std::ofstream out(p, std::ios::binary);
  out << content;
}

struct EnvGuard {
  std::string name;
  bool had_value = false;
  std::string old_value;

  explicit EnvGuard(const char* var) : name(var) {
    if (const char* v = std::getenv(var)) {
      had_value = true;
      old_value = v;
    }
  }
  ~EnvGuard() {
    if (had_value) {
      setenv(name.c_str(), old_value.c_str(), 1);
    } else {
      unsetenv(name.c_str());
    }
  }
};

}  // namespace

int main() {
  EnvGuard g1("ECC_PLACEOPT_FLUTE_LUT_DIR");
  EnvGuard g2("ECC_PLACEOPT_XPLACE_FLUTE_DIR");
  EnvGuard g3("ECC_PLACEOPT_SHARE_DIR");
  unsetenv("ECC_PLACEOPT_FLUTE_LUT_DIR");
  unsetenv("ECC_PLACEOPT_XPLACE_FLUTE_DIR");
  unsetenv("ECC_PLACEOPT_SHARE_DIR");

  // 1. Default self-relative discovery finds both distinct LUT sets.
  const fs::path dp_dir = ecc_placeopt::flute_lut_dir();
  const fs::path xp_dir = ecc_placeopt::xplace_flute_lut_dir();
  check(fs::is_regular_file(dp_dir / "POWV9.dat"), "DreamPlace POWV9.dat exists");
  check(fs::is_regular_file(dp_dir / "POST9.dat"), "DreamPlace POST9.dat exists");
  check(fs::is_regular_file(xp_dir / "POWV9.dat"), "Xplace POWV9.dat exists");
  check(fs::is_regular_file(xp_dir / "POST9.dat"), "Xplace POST9.dat exists");
  check(dp_dir != xp_dir, "DreamPlace and Xplace LUT directories must be distinct");

  const std::string dp_powv_sha = ecc_placeopt::sha256_file((dp_dir / "POWV9.dat").string());
  const std::string xp_powv_sha = ecc_placeopt::sha256_file((xp_dir / "POWV9.dat").string());
  check(dp_powv_sha != xp_powv_sha, "DreamPlace and Xplace POWV9.dat tables have distinct binary contents");
  check(ecc_placeopt::ops::flute_powv_file() == (dp_dir / "POWV9.dat").string(), "ops::flute_powv_file matches");
  check(ecc_placeopt::ops::flute_post_file() == (dp_dir / "POST9.dat").string(), "ops::flute_post_file matches");

  // 2. Temporary directory tests for strict environment overrides.
  std::string tmpl = (fs::temp_directory_path() / "ecc_placeopt_lut_test_XXXXXX").string();
  check(mkdtemp(tmpl.data()) != nullptr, "mkdtemp succeeded");
  const fs::path tmp_root = fs::weakly_canonical(tmpl);

  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  } cleanup{tmp_root};

  // Strict failure when explicit override points to missing/incomplete tables.
  setenv("ECC_PLACEOPT_FLUTE_LUT_DIR", (tmp_root / "missing").c_str(), 1);
  check_throws([] { ecc_placeopt::flute_lut_dir(); }, "Invalid ECC_PLACEOPT_FLUTE_LUT_DIR must throw");
  unsetenv("ECC_PLACEOPT_FLUTE_LUT_DIR");

  setenv("ECC_PLACEOPT_XPLACE_FLUTE_DIR", (tmp_root / "missing").c_str(), 1);
  check_throws([] { ecc_placeopt::xplace_flute_lut_dir(); }, "Invalid ECC_PLACEOPT_XPLACE_FLUTE_DIR must throw");
  unsetenv("ECC_PLACEOPT_XPLACE_FLUTE_DIR");

  setenv("ECC_PLACEOPT_SHARE_DIR", (tmp_root / "empty_share").c_str(), 1);
  check_throws([] { ecc_placeopt::flute_lut_dir(); }, "Invalid ECC_PLACEOPT_SHARE_DIR must throw for DreamPlace");
  check_throws([] { ecc_placeopt::xplace_flute_lut_dir(); }, "Invalid ECC_PLACEOPT_SHARE_DIR must throw for Xplace");
  unsetenv("ECC_PLACEOPT_SHARE_DIR");

  // Valid ECC_PLACEOPT_SHARE_DIR override.
  const fs::path custom_share = tmp_root / "share" / "ecc-placeopt";
  write_dummy_file(custom_share / "flute" / "lut.ICCAD2015" / "POWV9.dat", "dp_powv");
  write_dummy_file(custom_share / "flute" / "lut.ICCAD2015" / "POST9.dat", "dp_post");
  write_dummy_file(custom_share / "xplace" / "flute" / "POWV9.dat", "xp_powv");
  write_dummy_file(custom_share / "xplace" / "flute" / "POST9.dat", "xp_post");

  setenv("ECC_PLACEOPT_SHARE_DIR", custom_share.c_str(), 1);
  check(ecc_placeopt::flute_lut_dir() == fs::weakly_canonical(custom_share / "flute" / "lut.ICCAD2015"),
        "ECC_PLACEOPT_SHARE_DIR resolves DreamPlace LUTs");
  check(ecc_placeopt::xplace_flute_lut_dir() == fs::weakly_canonical(custom_share / "xplace" / "flute"),
        "ECC_PLACEOPT_SHARE_DIR resolves Xplace LUTs");

  // Specific LUT env var takes precedence over ECC_PLACEOPT_SHARE_DIR.
  const fs::path direct_dp = tmp_root / "direct_dp";
  write_dummy_file(direct_dp / "POWV9.dat", "direct_powv");
  write_dummy_file(direct_dp / "POST9.dat", "direct_post");
  setenv("ECC_PLACEOPT_FLUTE_LUT_DIR", direct_dp.c_str(), 1);
  check(ecc_placeopt::flute_lut_dir() == fs::weakly_canonical(direct_dp),
        "ECC_PLACEOPT_FLUTE_LUT_DIR overrides ECC_PLACEOPT_SHARE_DIR");

  return 0;
}
