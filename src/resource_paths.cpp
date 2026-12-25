#include <ecc_placeopt/resource_paths.h>

#include <dlfcn.h>

#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>

namespace ecc_placeopt {

namespace {

namespace fs = std::filesystem;

void anchor_symbol() {}

bool has_flute_tables(const fs::path& dir) {
  std::error_code ec1, ec2;
  return fs::is_regular_file(dir / "POWV9.dat", ec1) && !ec1
      && fs::is_regular_file(dir / "POST9.dat", ec2) && !ec2;
}

fs::path require_flute_tables(const fs::path& dir, const char* source_desc) {
  if (!has_flute_tables(dir)) {
    throw std::runtime_error(std::string("ecc-placeopt: FLUTE lookup tables (POWV9.dat, POST9.dat) not found at ")
                             + dir.string() + " (" + source_desc + ")");
  }
  std::error_code ec;
  const fs::path canonical = fs::weakly_canonical(fs::absolute(dir, ec), ec);
  return ec ? dir : canonical;
}

fs::path self_binary_dir() {
  std::error_code ec;
  const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
  if (!ec && !exe.empty()) {
    const fs::path resolved = fs::weakly_canonical(exe, ec);
    return (ec ? exe : resolved).parent_path();
  }
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&anchor_symbol), &info) != 0 && info.dli_fname && *info.dli_fname) {
    const fs::path dso(info.dli_fname);
    const fs::path resolved = fs::weakly_canonical(fs::absolute(dso, ec), ec);
    return (ec ? dso : resolved).parent_path();
  }
  return fs::current_path(ec);
}

fs::path resolve_lut_dir(const char* specific_env, const fs::path& share_subpath, const fs::path& source_tree_subpath,
                         const char* label) {
  if (const char* override_dir = std::getenv(specific_env); override_dir && *override_dir) {
    return require_flute_tables(fs::path(override_dir), specific_env);
  }
  if (const char* share_dir = std::getenv("ECC_PLACEOPT_SHARE_DIR"); share_dir && *share_dir) {
    return require_flute_tables(fs::path(share_dir) / share_subpath, "ECC_PLACEOPT_SHARE_DIR");
  }

  const fs::path start_dir = self_binary_dir();
  fs::path cur = start_dir;
  for (int depth = 0; depth <= 6 && !cur.empty(); ++depth) {
    const fs::path packaged = cur / "share" / "ecc-placeopt" / share_subpath;
    if (has_flute_tables(packaged)) {
      std::error_code ec;
      const fs::path canonical = fs::weakly_canonical(packaged, ec);
      return ec ? packaged : canonical;
    }
    const fs::path in_tree = cur / source_tree_subpath;
    if (has_flute_tables(in_tree)) {
      std::error_code ec;
      const fs::path canonical = fs::weakly_canonical(in_tree, ec);
      return ec ? in_tree : canonical;
    }
    const fs::path parent = cur.parent_path();
    if (parent == cur) break;
    cur = parent;
  }

  throw std::runtime_error(std::string("ecc-placeopt: unable to locate ") + label
                           + " FLUTE lookup tables relative to '" + start_dir.string()
                           + "'; set " + specific_env + " or ECC_PLACEOPT_SHARE_DIR");
}

}  // namespace

fs::path flute_lut_dir() {
  return resolve_lut_dir("ECC_PLACEOPT_FLUTE_LUT_DIR",
                         fs::path("flute") / "lut.ICCAD2015",
                         fs::path("thirdparty") / "flute" / "lut.ICCAD2015",
                         "DreamPlace ICCAD2015");
}

fs::path xplace_flute_lut_dir() {
  return resolve_lut_dir("ECC_PLACEOPT_XPLACE_FLUTE_DIR",
                         fs::path("xplace") / "flute",
                         fs::path("thirdparty") / "xplace" / "thirdparty" / "flute",
                         "Xplace GPUGR");
}

}  // namespace ecc_placeopt
