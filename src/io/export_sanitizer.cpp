#include <ecc_placeopt/io/export_sanitizer.h>

#include "PlaceoptSession.h"

namespace ecc_placeopt::io {

std::size_t pruneEmptyPowerGroundStubNets() {
  return ecc_placeopt_native::pruneEmptyPowerGroundStubNets();
}

bool exportCleanDef(const std::filesystem::path& def_path, bool allow_prune) {
  if (allow_prune) {
    pruneEmptyPowerGroundStubNets();
  }
  return ecc_placeopt_native::saveDef(def_path);
}

bool exportCleanVerilog(const std::filesystem::path& verilog_path, bool allow_prune) {
  if (allow_prune) {
    pruneEmptyPowerGroundStubNets();
  }
  return ecc_placeopt_native::saveNetlist(verilog_path);
}

}  // namespace ecc_placeopt::io
